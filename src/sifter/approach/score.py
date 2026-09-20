import torch
import torch.fft as tfft
import torch.nn.functional as tfn
from typing import Optional, Tuple, Union
from sifter.approach.class2d import verify_mask_exceeds_search

# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------

def _align_images_to_pairs(
    images: torch.Tensor,     # (N, H, W)
    best_dy: torch.Tensor,    # (N, M)
    best_dx: torch.Tensor,    # (N, M)
    mask: torch.Tensor,       # (H, W)
) -> torch.Tensor:
    """
    Per-pair shift + mask, using the convention template(y,x) ~= image(y+dy, x+dx)
    (matching masked_ncc_max_shift). Returns (N, M, H, W).
    """
    N, H, W = images.shape
    M = best_dy.shape[1]
    device = images.device

    expanded = images.unsqueeze(1).expand(N, M, H, W).reshape(N * M, H, W)
    dy_flat = best_dy.reshape(-1)
    dx_flat = best_dx.reshape(-1)

    row_idx = torch.arange(H, device=device).view(1, H, 1) + dy_flat.view(-1, 1, 1)
    col_idx = torch.arange(W, device=device).view(1, 1, W) + dx_flat.view(-1, 1, 1)
    valid = (row_idx >= 0) & (row_idx < H) & (col_idx >= 0) & (col_idx < W)
    row_idx_c = row_idx.clamp(0, H - 1)
    col_idx_c = col_idx.clamp(0, W - 1)

    batch_idx = torch.arange(N * M, device=device).view(-1, 1, 1)
    gathered = expanded[batch_idx, row_idx_c, col_idx_c] * valid

    return gathered.reshape(N, M, H, W) * mask


def _radial_bins(H: int, W: int, n_bins: Optional[int], pixel_size: float, device,
                  max_freq: Optional[float] = None):
    """
    Build radial (ring) frequency bins for an (H, W) real-space image's
    rfft2 grid.

    Parameters
    ----------
    H, W : image height/width in pixels.
    n_bins : number of radial bins; defaults to min(H, W) // 2 if None.
    pixel_size : Angstrom/pixel (or any consistent physical unit); used to
        convert pixel-grid frequencies into cycles per physical unit via
        `fftfreq`/`rfftfreq`.
    device : torch device to build the grids on.
    max_freq : optional cap on the maximum frequency considered (same units
        as pixel_size^-1). Internally clamped to the Nyquist frequency
        1/(2*pixel_size); pixels beyond this radius are excluded via
        `in_range`.

    Returns
    -------
    bin_idx : (H, Wf) long tensor, radial bin index of each rfft2 frequency.
    centers : (n_bins,) center frequency of each bin.
    n_bins  : int, resolved number of bins (echoes input, or the computed
              default if `n_bins` was None).
    in_range : (H, Wf) bool tensor, True for frequencies <= max_freq.
        Bins beyond this (e.g. the corners of the rfft grid, which can
        exceed the 1D Nyquist frequency) must be excluded/weighted out by
        the caller -- `bin_idx` alone will silently clamp them into the
        last bin.
    """
    ky = tfft.fftfreq(H, d=pixel_size, device=device).view(H, 1)
    kx = tfft.rfftfreq(W, d=pixel_size, device=device).view(1, -1)
    r = torch.sqrt(ky ** 2 + kx ** 2)

    nyquist = 1.0 / (2.0 * pixel_size)
    if max_freq is None:
        max_freq = nyquist
    max_freq = min(max_freq, nyquist)   # never allow evaluating beyond Nyquist

    if n_bins is None:
        n_bins = min(H, W) // 2

    edges = torch.linspace(0, max_freq, n_bins + 1, device=device)
    bin_idx = torch.clamp(torch.bucketize(r, edges, right=True) - 1, 0, n_bins - 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    in_range = r <= max_freq
    return bin_idx, centers, n_bins, in_range


def _ring_sum(values: torch.Tensor, bin_idx: torch.Tensor, n_bins: int) -> torch.Tensor:
    """
    Sum `values` over pixels sharing the same radial bin.

    Parameters
    ----------
    values : (..., H, Wf) tensor to be reduced (e.g. per-frequency power or
        cross-power), with arbitrary leading batch dimensions.
    bin_idx : (H, Wf) long tensor mapping each pixel to a radial bin
        (as produced by `_radial_bins`).
    n_bins : total number of radial bins.

    Returns
    -------
    (..., n_bins) tensor, the sum of `values` within each radial bin.
    Callers are responsible for zeroing out any pixels that should not
    contribute (e.g. via an `in_range` mask) before calling this.
    """
    lead_shape = values.shape[:-2]
    flat_vals = values.reshape(*lead_shape, -1)
    flat_idx = bin_idx.reshape(-1).long()
    idx_exp = flat_idx.expand(*lead_shape, flat_idx.numel()).contiguous()
    out = values.new_zeros(*lead_shape, n_bins)
    out.scatter_add_(-1, idx_exp, flat_vals)
    return out


def _rfft_multiplicity(H: int, W: int, device) -> torch.Tensor:
    """
    Per-pixel multiplicity weight for summing over an rfft2 half-plane as
    if it were the full 2D FFT.

    An rfft2 of a real (H, W) image stores all H rows but only the
    kx in [0, W//2] columns; the remaining columns are redundant by
    Hermitian symmetry (F(-ky, -kx) = conj(F(ky, kx))) and are not stored.
    For interior columns (0 < kx < W//2), the missing conjugate-symmetric
    half must be accounted for by weighting that column by 2. Columns
    kx = 0 and kx = W//2 (Nyquist, only present if W is even) are
    self-paired across rows (their conjugate partner lies at a different
    *row* index, which is already separately present in the array), so
    they get weight 1.

    Returns
    -------
    (H, Wf) float tensor of weights (2.0 everywhere except columns 0 and,
    if W is even, W//2, which get 1.0).
    """
    Wf = W // 2 + 1
    weight = torch.full((H, Wf), 2.0, device=device)
    weight[:, 0] = 1.0
    if W % 2 == 0:
        weight[:, -1] = 1.0
    return weight


def _gather_best(x: torch.Tensor, best_idx: torch.Tensor) -> torch.Tensor:
    """
    Select, for each row n, the slice of `x` along dim 1 indexed by
    `best_idx[n]`.

    Parameters
    ----------
    x : (N, M, ...) tensor.
    best_idx : (N,) long tensor of indices into the M dimension.

    Returns
    -------
    (N, ...) tensor, `x[n, best_idx[n], ...]` for each n.
    """
    N = x.shape[0]
    return x[torch.arange(N, device=x.device), best_idx]

# --------------------------------------------------------------------------
# Additional helpers
# --------------------------------------------------------------------------

def _frc_crossing_frequency(
    frc_curves: torch.Tensor,     # (..., n_bins)
    freqs: torch.Tensor,          # (n_bins,)
    threshold: float = 0.143,
    min_consecutive_below: int = 1,
) -> torch.Tensor:
    """
    Interpolated spatial frequency at which `frc_curves` first drops below
    `threshold`, scanning from low to high frequency -- the standard
    FSC/FRC resolution criterion. Higher returned value = better/finer
    resolution match.

    `min_consecutive_below` > 1 requires the curve to stay below threshold
    for that many consecutive bins before accepting the crossing, which
    guards against a single noisy dip producing a spuriously poor
    resolution estimate.

    Edge cases:
      - curve never drops below threshold -> returns freqs[-1] (Nyquist,
        i.e. the best resolution measurable given the box/pixel size).
      - curve is already below threshold at the first bin -> returns
        freqs[0] (worst possible score).
    """
    *lead, n_bins = frc_curves.shape
    device = frc_curves.device
    below = frc_curves < threshold

    if min_consecutive_below > 1:
        k = min_consecutive_below
        below_f = below.float()
        cum = torch.cat(
            [torch.zeros(*below_f.shape[:-1], 1, device=device), below_f.cumsum(dim=-1)],
            dim=-1,
        )
        window_sum = cum[..., k:] - cum[..., :-k]        # sum of k consecutive bins starting at i
        sustained_partial = window_sum >= k
        pad_len = n_bins - sustained_partial.shape[-1]
        sustained = torch.cat([sustained_partial, below[..., -pad_len:]], dim=-1) if pad_len > 0 else sustained_partial
    else:
        sustained = below

    idx_range = torch.arange(n_bins, device=device).expand_as(sustained)
    sentinel = torch.full_like(idx_range, n_bins)
    first_below = torch.where(sustained, idx_range, sentinel).min(dim=-1).values   # (...,)

    never_crosses = first_below == n_bins
    at_dc = first_below == 0
    safe_idx = first_below.clamp(1, n_bins - 1)

    f_hi = freqs[safe_idx]
    f_lo = freqs[safe_idx - 1]
    frc_hi = torch.gather(frc_curves, -1, safe_idx.unsqueeze(-1)).squeeze(-1)
    frc_lo = torch.gather(frc_curves, -1, (safe_idx - 1).unsqueeze(-1)).squeeze(-1)

    denom = frc_hi - frc_lo
    denom = torch.where(denom.abs() < 1e-8, torch.full_like(denom, 1e-8), denom)
    t = ((threshold - frc_lo) / denom).clamp(0.0, 1.0)
    f_cross = f_lo + t * (f_hi - f_lo)

    f_cross = torch.where(never_crosses, freqs[-1].expand_as(f_cross), f_cross)
    f_cross = torch.where(at_dc, freqs[0].expand_as(f_cross), f_cross)
    return f_cross


def _dpr_crossing_frequency(
    dpr_curves: torch.Tensor,     # (..., n_bins)
    freqs: torch.Tensor,          # (n_bins,)
    threshold: float = 0.785,     # radians; default ~45 degrees
    min_consecutive_above: int = 1,
) -> torch.Tensor:
    """
    Interpolated spatial frequency at which `dpr_curves` first rises above
    `threshold`, scanning from low to high frequency. Higher returned value
    = better/finer resolution match (phase agreement persists further).

    Edge cases:
      - curve never rises above threshold -> returns freqs[-1] (Nyquist).
      - curve is already above threshold at the first bin -> returns freqs[0].
    """
    *lead, n_bins = dpr_curves.shape
    device = dpr_curves.device
    above = dpr_curves > threshold

    if min_consecutive_above > 1:
        k = min_consecutive_above
        above_f = above.float()
        cum = torch.cat(
            [torch.zeros(*above_f.shape[:-1], 1, device=device), above_f.cumsum(dim=-1)],
            dim=-1,
        )
        window_sum = cum[..., k:] - cum[..., :-k]
        sustained_partial = window_sum >= k
        pad_len = n_bins - sustained_partial.shape[-1]
        sustained = torch.cat([sustained_partial, above[..., -pad_len:]], dim=-1) if pad_len > 0 else sustained_partial
    else:
        sustained = above

    idx_range = torch.arange(n_bins, device=device).expand_as(sustained)
    sentinel = torch.full_like(idx_range, n_bins)
    first_above = torch.where(sustained, idx_range, sentinel).min(dim=-1).values

    never_crosses = first_above == n_bins
    at_dc = first_above == 0
    safe_idx = first_above.clamp(1, n_bins - 1)

    f_hi = freqs[safe_idx]
    f_lo = freqs[safe_idx - 1]
    dpr_hi = torch.gather(dpr_curves, -1, safe_idx.unsqueeze(-1)).squeeze(-1)
    dpr_lo = torch.gather(dpr_curves, -1, (safe_idx - 1).unsqueeze(-1)).squeeze(-1)

    denom = dpr_hi - dpr_lo
    denom = torch.where(denom.abs() < 1e-8, torch.full_like(denom, 1e-8), denom)
    t = ((threshold - dpr_lo) / denom).clamp(0.0, 1.0)
    f_cross = f_lo + t * (f_hi - f_lo)

    f_cross = torch.where(never_crosses, freqs[-1].expand_as(f_cross), f_cross)
    f_cross = torch.where(at_dc, freqs[0].expand_as(f_cross), f_cross)
    return f_cross


def _separable_window_filter(x: torch.Tensor, kernel_1d: torch.Tensor) -> torch.Tensor:
    """
    Apply a separable 2D sliding-window filter to a batch of images via two
    1D convolutions.

    Parameters
    ----------
    x : (B, H, W) tensor.
    kernel_1d : (win_size,) tensor, already normalized to sum to 1; win_size
        must be odd so the zero padding is symmetric.

    Returns
    -------
    (B, H, W) tensor. The border is zero-padded, so windows within
    win_size // 2 of the edge are contaminated; callers must restrict
    themselves to the fully-supported region (see `_window_valid_region`).
    """
    B, H, W = x.shape
    w = kernel_1d.numel()
    p = w // 2
    k = kernel_1d.to(dtype=x.dtype, device=x.device)
    out = tfn.conv2d(x.reshape(B, 1, H, W), k.view(1, 1, w, 1), padding=(p, 0))
    out = tfn.conv2d(out, k.view(1, 1, 1, w), padding=(0, p))
    return out.reshape(B, H, W)


def _ssim_window(
    win_size: int,
    gaussian_sigma: Optional[float],
    device,
    dtype,
) -> Tuple[torch.Tensor, float]:
    """
    Build the 1D separable SSIM sliding window and its covariance
    normalization factor.

    `gaussian_sigma=None` gives a uniform (box) window of `win_size`, with
    the usual unbiased NP/(NP-1) covariance correction (NP = win_size**2).
    A float gives a truncated Gaussian window (the original Wang et al.
    formulation uses win_size=11, sigma=1.5), for which the weights already
    act as a normalized kernel and no correction is applied -- matching
    skimage's `gaussian_weights=True` behavior.
    """
    if win_size % 2 == 0 or win_size < 3:
        raise ValueError(f"win_size must be an odd integer >= 3, got {win_size}.")

    if gaussian_sigma is None:
        kernel = torch.full((win_size,), 1.0 / win_size, device=device, dtype=dtype)
        np_pix = float(win_size ** 2)
        cov_norm = np_pix / (np_pix - 1.0)
    else:
        offsets = torch.arange(win_size, device=device, dtype=dtype) - win_size // 2
        kernel = torch.exp(-0.5 * (offsets / gaussian_sigma) ** 2)
        kernel = kernel / kernel.sum()
        cov_norm = 1.0

    return kernel, cov_norm


def _window_valid_region(support: torch.Tensor, win_size: int) -> torch.Tensor:
    """
    Pixels whose entire win_size x win_size neighborhood lies inside
    `support` (a bool (H, W) mask) *and* inside the image.

    Because the box filter is zero-padded, windows overhanging the image
    border also fail the test, so the returned region is exactly the set of
    positions where local SSIM statistics are computed from real, unmasked
    data only.
    """
    support_f = support.to(torch.float32)
    box = torch.full((win_size,), 1.0 / win_size, device=support.device, dtype=torch.float32)
    frac = _separable_window_filter(support_f.unsqueeze(0), box).squeeze(0)
    return frac >= 1.0 - 1e-5


def _normalize_in_support(
    x: torch.Tensor,
    support: torch.Tensor,
    n_support: torch.Tensor,
    mode: str,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Put `x` (already zeroed outside `support`) on a common dynamic range,
    using statistics gathered only from inside the support region.

    Parameters
    ----------
    x : (..., H, W) tensor; every leading batch element is normalized
        independently.
    support : (H, W) bool mask of pixels that carry signal.
    n_support : 0-d tensor, `support.sum()`.
    mode : "zscore" -- zero mean / unit standard deviation inside the
        support (robust, keeps the SSIM contrast and structure terms
        meaningful, but the resulting range is only nominally +-3);
        "minmax" -- affinely rescaled so the support spans [0, 1] exactly
        (matches the textbook L=1 convention, but two outlier pixels set
        the range).

    Returns
    -------
    Tensor of the same shape, re-zeroed outside the support.
    """
    dims = (-2, -1)
    support_f = support.to(x.dtype)

    if mode == "zscore":
        mu = x.sum(dims, keepdim=True) / n_support
        var = (x ** 2).sum(dims, keepdim=True) / n_support - mu ** 2
        out = (x - mu) / torch.sqrt(var.clamp(min=eps))
    elif mode == "minmax":
        big = torch.finfo(x.dtype).max
        lo = torch.where(support, x, torch.full_like(x, big)).amin(dims, keepdim=True)
        hi = torch.where(support, x, torch.full_like(x, -big)).amax(dims, keepdim=True)
        out = (x - lo) / (hi - lo).clamp(min=eps)
    else:
        raise ValueError(f"normalization must be 'zscore' or 'minmax', got {mode!r}.")

    return out * support_f


# --------------------------------------------------------------------------
# Filtering functions based on Relion metadata
# --------------------------------------------------------------------------

def _interp_1d(
    query: torch.Tensor,
    xp: torch.Tensor,
    fp: torch.Tensor,
    right_value: float = 0.0,
) -> torch.Tensor:
    """
    Piecewise-linear interpolation of fp(xp) evaluated at `query`.
    Assumes xp is sorted ascending.

    - Queries below xp[0] are clamped to fp[0] (flat extrapolation toward DC).
    - Queries above xp[-1] are set to `right_value` (default 0.0), since the
      star file simply has no SSNR estimate beyond its own Nyquist -- treating
      it as "no information" rather than extrapolating is the safer default.

    Parameters
    ----------
    query : tensor of x-values to evaluate at, any shape.
    xp : (n_shells,) tensor of sorted sample x-values, shared across `fp`'s
        batch (if any).
    fp : (n_shells,) or (B, n_shells) tensor of sample y-values.
        - 1D: a single profile, applied to every element of `query`;
          output shape == query.shape.
        - 2D (a batch of B profiles sharing the same `xp`): each profile is
          interpolated at every element of `query` independently; output
          shape == (B, *query.shape).
    right_value : value assigned where query > xp[-1].

    Returns
    -------
    query.shape, or (B, *query.shape) if `fp` is 2D.
    """
    batched_input = fp.dim() == 2
    fp2 = fp if batched_input else fp.unsqueeze(0)    # (B, n_shells), B=1 if not batched

    q_shape = query.shape
    q = query.reshape(-1)                              # (Q,)

    idx = torch.searchsorted(xp, q, right=False).clamp(1, len(xp) - 1)   # (Q,)
    x0, x1 = xp[idx - 1], xp[idx]
    t = ((q - x0) / (x1 - x0).clamp(min=1e-12)).clamp(0, 1)              # (Q,)

    y0 = fp2[:, idx - 1]    # (B, Q)
    y1 = fp2[:, idx]        # (B, Q)
    interp = y0 + t.unsqueeze(0) * (y1 - y0)            # (B, Q)

    below = (q < xp[0]).unsqueeze(0)                     # (1, Q), broadcasts over B
    above = (q > xp[-1]).unsqueeze(0)                    # (1, Q)
    interp = torch.where(below, fp2[:, :1], interp)
    interp = torch.where(above, torch.full_like(interp, right_value), interp)

    interp = interp.reshape(fp2.shape[0], *q_shape)
    return interp if batched_input else interp.squeeze(0)


def _broadcast_shell_profile(x: torch.Tensor, n_templates: int, name: str) -> torch.Tensor:
    """
    Standardize a per-shell profile (e.g. rlnReferenceTau2/Sigma2) to shape
    (B, n_shells) with B in {1, n_templates}, suitable for broadcasting
    against a batch of `n_templates` templates.

    Accepts:
      - 1D (n_shells,): a single profile shared across all templates -> (1, n_shells).
      - 2D (n_templates, n_shells): one profile per template, used as-is.
    """
    if x.dim() == 1:
        return x.unsqueeze(0)
    elif x.dim() == 2:
        if x.shape[0] != n_templates:
            raise ValueError(
                f"{name} has leading dimension {x.shape[0]}, but there are "
                f"{n_templates} templates; expected shape (n_shells,) -- "
                f"shared across all templates -- or (n_templates, n_shells)."
            )
        return x
    else:
        raise ValueError(f"{name} must be 1D (n_shells,) or 2D (n_templates, n_shells).")


def apply_tau2_sigma2_filter(
    templates: torch.Tensor,        # (M, H, W)
    rln_resolution: torch.Tensor,   # (n_shells,) spatial frequency, cycles/Angstrom -- shared across templates
    rln_tau2: torch.Tensor,         # (n_shells,) or (M, n_shells) rlnReferenceTau2
    rln_sigma2: torch.Tensor,       # (n_shells,) or (M, n_shells) rlnReferenceSigma2
    mask: torch.Tensor,             # (H, W) soft circular mask
    pixel_size: float,              # Angstrom / pixel, for the *templates*
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Apply an SSNR-based (tau2/sigma2) filter to a copy of `templates`, so that
    their spectral content matches the effective per-frequency reliability of
    a RELION 2D class average (rather than the near-ideal spectrum of a
    downsampled high-resolution reference).

    Templates are masked, Fourier transformed, weighted by
    sqrt(tau2(f)/sigma2(f)) (interpolated from the star file's 1D shell
    profile onto the templates' own 2D frequency grid), inverse transformed,
    and re-masked.

    Parameters
    ----------
    rln_resolution :
        1D tensor of shape (n_shells,), in cycles/Angstrom (RELION's
        `_rlnResolution` convention). Shared across all M templates -- the
        shell frequencies themselves don't vary per template/class, only
        the tau2/sigma2 values sampled on them do.
    rln_tau2, rln_sigma2 :
        Either:
          - 1D, shape (n_shells,): a single shell profile (e.g. from one
            Relion class) applied identically to every template -- the
            original behavior.
          - 2D, shape (M, n_shells): one profile per template, e.g.
            `rln_tau2[n]` / `rln_sigma2[n]` (taken from the nth class's
            rows in the model starfile) are applied to `templates[n]`.
        `rln_tau2` and `rln_sigma2` may independently be 1D or 2D -- e.g. a
        single shared sigma2 combined with a per-template tau2 broadcasts
        as expected.
    pixel_size :
        Pixel size of `templates`, in Angstrom/pixel. Note this can differ
        from the pixel size used during 2D classification -- the frequency
        grid is built from the templates' own box size and pixel size, and
        the star-file spectrum is interpolated onto it, so mismatched box
        sizes/pixel sizes between templates and class averages are handled
        correctly as long as both are given in physical units (Angstrom).

    Returns
    -------
    filtered_templates : (M, H, W)
    """
    device = templates.device
    M, H, W = templates.shape

    tau2_b = _broadcast_shell_profile(rln_tau2.to(device), M, "rln_tau2")       # (1 or M, n_shells)
    sigma2_b = _broadcast_shell_profile(rln_sigma2.to(device), M, "rln_sigma2")  # (1 or M, n_shells)

    # SSNR(f) = tau2(f) / sigma2(f), clamp to avoid negative estimates
    # (RELION's tau2 can dip slightly negative at high resolution where
    # there's essentially no signal). Broadcasts to (M, n_shells) if either
    # input is per-template.
    ssnr_1d = (tau2_b / (sigma2_b + eps)).clamp(min=0)   # (1 or M, n_shells)
    freqs_1d = rln_resolution.to(device)                  # (n_shells,)

    order = torch.argsort(freqs_1d)
    freqs_1d = freqs_1d[order]
    ssnr_1d = ssnr_1d[:, order]

    # 2D frequency grid (cycles/Angstrom) matching the templates' box/pixel size
    ky = tfft.fftfreq(H, d=pixel_size, device=device).view(H, 1)
    kx = tfft.rfftfreq(W, d=pixel_size, device=device).view(1, -1)
    freq_grid = torch.sqrt(ky ** 2 + kx ** 2)          # (H, Wf)

    ssnr_2d = _interp_1d(freq_grid, freqs_1d, ssnr_1d, right_value=0.0)  # (1 or M, H, Wf)
    weight = ssnr_2d.clamp(min=0)                       # (1 or M, H, Wf)

    masked = templates * mask
    F = tfft.rfft2(masked)                              # (M, H, Wf)
    F_filtered = F * torch.sqrt(weight)                  # broadcasts against F
    filtered_templates = tfft.irfft2(F_filtered, s=(H, W))

    return filtered_templates * mask


def apply_resolution_bfactor_filter(
    images: torch.Tensor,                                   # (N, H, W)
    estimated_resolution: Union[float, torch.Tensor],       # scalar, or (N,) tensor, Angstrom
    mask: torch.Tensor,                                      # (H, W)
    pixel_size: float,                                       # Angstrom/pixel
    attenuation_at_cutoff: float = 0.5,
    hard_lowpass: bool = False,
    lowpass_width_frac: float = 0.2,
) -> torch.Tensor:
    """
    Apply a smooth B-factor low-pass filter derived from a per-class (or
    single, shared) resolution estimate, in place of the (much steeper,
    noisier) per-shell tau2/sigma2 Wiener weight.

    filter(f) = exp( -B * f^2 / 4 ),  with B chosen so that
    filter(f_cutoff) == attenuation_at_cutoff exactly at f_cutoff = 1/estimated_resolution.

    This is the standard crystallographic/cryo-EM "B-factor" convention:
    a direct multiplicative filter on Fourier amplitudes (not a sqrt-weight
    for a correlation formula), applied identically to both images being
    compared. Because it's smooth and monotonic in f^2, it preserves far
    more mid/high-frequency amplitude than the raw SSNR curve, while still
    respecting the class's nominal resolution limit.

    Set `hard_lowpass=True` to additionally impose a raised-cosine hard
    cutoff a bit beyond `estimated_resolution` (width controlled by
    `lowpass_width_frac`), if you want to strictly exclude frequencies
    beyond the claimed resolution regardless of the smooth B-factor tail.

    Parameters
    ----------
    estimated_resolution : float, 0-d tensor, or (N,) tensor
        Resolution estimate(s), in Angstrom.
        - Scalar (python float or 0-d tensor): the *same* cutoff is applied
          to every image in the batch. This is the mode intended for
          templates, e.g. filtering all M projections of a reference to a
          single target resolution.
        - 1-D tensor of shape (N,): the nth image is filtered using
          `estimated_resolution[n]`. This is the mode intended for a batch
          of Relion class averages, each with its own
          `rlnEstimatedResolution`, e.g.
          `apply_resolution_bfactor_filter(class_averages, per_class_res, ...)`
          where `per_class_res[n]` corresponds to `class_averages[n]`.
    """
    device = images.device
    N, H, W = images.shape

    res = torch.as_tensor(estimated_resolution, device=device, dtype=images.dtype)
    if res.dim() == 0:
        # Scalar: identical cutoff for every image in the batch (template mode).
        res = res.view(1, 1, 1)
    elif res.dim() == 1:
        if res.shape[0] != N:
            raise ValueError(
                f"estimated_resolution has shape {tuple(res.shape)}, but "
                f"images has N={N}; expected a scalar or a 1-D tensor of length N."
            )
        res = res.view(N, 1, 1)   # per-image cutoff (class-average mode)
    else:
        raise ValueError("estimated_resolution must be a scalar or a 1-D (N,) tensor.")

    f_cutoff = 1.0 / res   # (1,1,1) or (N,1,1), cycles/Angstrom

    ky = tfft.fftfreq(H, d=pixel_size, device=device).view(H, 1)
    kx = tfft.rfftfreq(W, d=pixel_size, device=device).view(1, -1)
    freq_grid = torch.sqrt(ky ** 2 + kx ** 2)          # (H, Wf), cycles/Angstrom

    log_att = torch.log(torch.tensor(attenuation_at_cutoff, device=device))
    B = -4.0 * log_att / (f_cutoff ** 2)                # (1,1,1) or (N,1,1)
    weight = torch.exp(-B * freq_grid ** 2 / 4.0)       # broadcasts -> (1,H,Wf) or (N,H,Wf)

    if hard_lowpass:
        f_lo = f_cutoff
        f_hi = f_cutoff * (1.0 + lowpass_width_frac)
        # freq_grid (H,Wf) broadcasts against f_lo/f_hi (1,1,1) or (N,1,1)
        # to give (1,H,Wf) or (N,H,Wf) -- no manual reshaping needed.
        ramp = 0.5 * (1 + torch.cos(
            torch.pi * (freq_grid - f_lo) / (f_hi - f_lo)
        ))
        cosine_mask = torch.where(freq_grid <= f_lo, torch.ones_like(ramp), ramp)
        cosine_mask = torch.where(freq_grid >= f_hi, torch.zeros_like(ramp), cosine_mask)
        weight = weight * cosine_mask

    masked = images * mask
    F = tfft.rfft2(masked)                              # (N, H, Wf)
    filtered = tfft.irfft2(F * weight, s=(H, W))         # weight broadcasts against F

    return filtered * mask

# --------------------------------------------------------------------------
# Scoring functions
# --------------------------------------------------------------------------

def masked_ncc_max_shift(
    images: torch.Tensor,      # (N, H, W)
    templates: torch.Tensor,   # (M, H, W)
    mask: torch.Tensor,        # (H, W)
    max_shift: int,
    return_shifts: bool = False,
):
    """
    Normalized cross-correlation (masked, mean/var normalized) maximized
    over integer (dy, dx) shifts in [-max_shift, max_shift].

    Convention: template(y, x) ~= image(y + dy, x + dx). This is the
    convention expected by `fourier_ring_correlation` and
    `differential_phase_residual` (via `_align_images_to_pairs`).

    Note: validity for each candidate (dy, dx) is defined purely by the mask
    evaluated in the *template's* coordinate frame (`mask[y0_t:y1_t, x0_t:x1_t]`),
    not the image's own (possibly miscentered) frame. This matches
    `_align_images_to_pairs`, which likewise gathers the image into the
    template's frame before applying a single fixed mask -- so the region used
    to select the best shift here is identical to the region used to score
    that shift downstream in `fourier_ring_correlation` /
    `differential_phase_residual`.

    Parameters
    ----------
    images : (N, H, W) input images (e.g. Relion 2D class averages).
    templates : (M, H, W) candidate templates (e.g. projections).
    mask : (H, W) shared soft/hard mask, in the common box coordinate frame.
    max_shift : maximum absolute integer shift (in pixels) to search in y
        and x independently.
    return_shifts : if True, also return the per-pair best (dy, dx).

    Returns
    -------
    best_score : (N, M)            scores for image-template pairs at best shift
                                   sole return unless return_shifts is True
    best_idx   : (N,)              index of highest-scoring template per image
    best_dy, best_dx : (N, M),     best shifts for each image-template pair
    """
    H, W = mask.shape
    N, M = images.shape[0], templates.shape[0]
    device = images.device

    best_score = torch.full((N, M), -float("inf"), device=device)
    best_dy = torch.zeros((N, M), dtype=torch.long, device=device)
    best_dx = torch.zeros((N, M), dtype=torch.long, device=device)

    if not verify_mask_exceeds_search(mask, max_shift):
        print("Warning: Mask may be clipped during translational search")

    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            y0_i, y1_i = max(0, dy), H + min(0, dy)
            x0_i, x1_i = max(0, dx), W + min(0, dx)
            y0_t, y1_t = max(0, -dy), H + min(0, -dy)
            x0_t, x1_t = max(0, -dx), W + min(0, -dx)

            if y1_i <= y0_i or x1_i <= x0_i:
                continue

            tmpl_mask = mask[y0_t:y1_t, x0_t:x1_t]
            mask_flat = tmpl_mask.reshape(-1)

            n_valid = mask_flat.sum()
            if n_valid == 0:
                continue

            img_patch = images[:, y0_i:y1_i, x0_i:x1_i].reshape(N, -1) * mask_flat
            tmpl_patch = templates[:, y0_t:y1_t, x0_t:x1_t].reshape(M, -1) * mask_flat

            img_mean = img_patch.sum(dim=1, keepdim=True) / n_valid
            tmpl_mean = tmpl_patch.sum(dim=1, keepdim=True) / n_valid

            img_c = (img_patch - img_mean) * mask_flat
            tmpl_c = (tmpl_patch - tmpl_mean) * mask_flat

            img_norm = img_c.norm(dim=1, keepdim=True)
            tmpl_norm = tmpl_c.norm(dim=1, keepdim=True)

            numerator = img_c @ tmpl_c.T
            denom = img_norm @ tmpl_norm.T
            score = numerator / denom.clamp(min=1e-8)

            improved = score > best_score
            best_score = torch.where(improved, score, best_score)
            best_dy = torch.where(improved, torch.full_like(best_dy, dy), best_dy)
            best_dx = torch.where(improved, torch.full_like(best_dx, dx), best_dx)

    if return_shifts:
        best_idx = best_score.argmax(dim=1)
        return best_score, best_idx, best_dy, best_dx
    return best_score


def fourier_ring_correlation(
    images: torch.Tensor,      # (N, H, W)
    templates: torch.Tensor,   # (M, H, W)
    mask: torch.Tensor,        # (H, W)
    max_shift: int,
    n_bins: Optional[int] = None,
    pixel_size: float = 1.0,
    frc_threshold: float = 0.143,
    min_consecutive_below: int = 1,
    return_shifts_and_curves: bool = False,
    precomputed_shifts: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
):
    """
    FRC(r) between every image and every template, at the best-aligned shift,
    evaluated only up to Nyquist (1/(2*pixel_size)).

    Templates are scored by the (interpolated) spatial frequency at which
    their FRC curve crosses below `frc_threshold` -- the standard resolution
    criterion -- rather than by the mean FRC value.

    Returns
    -------
    crossing_freqs : (N, M)      resolution (in freq units) at which each curve crosses frc_threshold
                                 sole return unless return_shifts_and_curves is True
    frc_curves     : (N, M, n_bins) FRC curves for each image-template pair
    freqs          : (n_bins,)   spatial frequency (1/pixel_size units), capped at Nyquist
    best_idx       : (N,)        template index with the highest crossing frequency (best resolution)
    shifts         : (N, 2)
    """
    N, H, W = images.shape
    device = images.device

    if precomputed_shifts is None:
        # masked_ncc_max_shift issues the mask/search-range warning itself
        _, _, best_dy, best_dx = masked_ncc_max_shift(images, templates, mask, max_shift, return_shifts=True)
    else:
        if not verify_mask_exceeds_search(mask, max_shift):
            print("Warning: Mask may be clipped during translational search")
        best_dy, best_dx = precomputed_shifts

    aligned = _align_images_to_pairs(images, best_dy, best_dx, mask)   # (N,M,H,W)
    masked_templates = templates * mask

    F_img = tfft.rfft2(aligned)                     # (N,M,H,Wf)
    F_tmpl = tfft.rfft2(masked_templates)            # (M,H,Wf)

    bin_idx, freqs, n_bins, in_range = _radial_bins(H, W, n_bins, pixel_size, device)
    weight = _rfft_multiplicity(H, W, device) * in_range.float()

    cross = F_img * torch.conj(F_tmpl).unsqueeze(0)
    num = _ring_sum(cross.real * weight, bin_idx, n_bins)

    p_img = _ring_sum((F_img.abs() ** 2) * weight, bin_idx, n_bins)
    p_tmpl = _ring_sum((F_tmpl.abs() ** 2) * weight, bin_idx, n_bins).unsqueeze(0)

    frc_curves = num / (torch.sqrt(p_img * p_tmpl) + 1e-12)

    crossing_freqs = _frc_crossing_frequency(
        frc_curves, freqs, threshold=frc_threshold, min_consecutive_below=min_consecutive_below
    )
    best_idx = crossing_freqs.argmax(dim=1)

    if return_shifts_and_curves:
        best_idx = crossing_freqs.argmax(dim=1)
        shifts = torch.stack([_gather_best(best_dy, best_idx),
                               _gather_best(best_dx, best_idx)], dim=1)
        return crossing_freqs, frc_curves, freqs, best_idx, shifts
    return crossing_freqs


def differential_phase_residual(
    images: torch.Tensor,
    templates: torch.Tensor,
    mask: torch.Tensor,
    max_shift: int,
    n_bins: Optional[int] = None,
    pixel_size: float = 1.0,
    dpr_threshold: float = 0.91,
    min_consecutive_above: int = 1,
    return_shifts_and_curves: bool = False,
    precomputed_shifts: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
):
    """
    Amplitude-weighted RMS phase difference per frequency ring (radians).
    Lower = better; complements FRC by isolating phase (structural) agreement.

    Templates are scored by the (interpolated) spatial frequency at which
    their DPR curve first rises above `dpr_threshold` and stays there
    (analogous to the FRC resolution criterion, but for phase residual) --
    i.e. the frequency up to which phase agreement is maintained -- rather
    than by the mean DPR value.

    Note: `dpr_threshold` defaults to 0.91 rad (~52 degrees) here, which is
    close to but not identical to the commonly cited "45 degree" DPR
    criterion (0.785 rad, the default of the `_dpr_crossing_frequency`
    helper when called directly). Pass `dpr_threshold=0.785` explicitly if
    you need the textbook 45-degree criterion.

    Returns
    -------
    crossing_freqs : (N, M)   frequency at which each curve rises above dpr_threshold 
                              sole return unless return_shifts_and_curves is True
    dpr_curves     : (N, M, n_bins)
    freqs          : (n_bins,)
    crossing_freqs : (N, M)   frequency at which each curve rises above dpr_threshold
    best_idx       : (N,)     template index with the highest crossing frequency
                              (i.e. phase agreement persists furthest)
    shifts         : (N, 2)
    """
    N, H, W = images.shape
    device = images.device

    if precomputed_shifts is None:
        # masked_ncc_max_shift issues the mask/search-range warning itself
        _, _, best_dy, best_dx = masked_ncc_max_shift(images, templates, mask, max_shift, return_shifts=True)
    else:
        if not verify_mask_exceeds_search(mask, max_shift):
            print("Warning: Mask may be clipped during translational search")
        best_dy, best_dx = precomputed_shifts

    aligned = _align_images_to_pairs(images, best_dy, best_dx, mask)
    masked_templates = templates * mask

    F_img = tfft.rfft2(aligned)
    F_tmpl = tfft.rfft2(masked_templates)

    amp_prod = F_img.abs() * F_tmpl.abs().unsqueeze(0)
    dphi = torch.angle(F_img) - torch.angle(F_tmpl).unsqueeze(0)
    dphi = torch.atan2(torch.sin(dphi), torch.cos(dphi))   # wrap to [-pi, pi]

    bin_idx, freqs, n_bins, in_range = _radial_bins(H, W, n_bins, pixel_size, device)
    weight = _rfft_multiplicity(H, W, device) * in_range.float()

    num = _ring_sum(amp_prod * dphi ** 2, bin_idx, n_bins)
    den = _ring_sum(amp_prod, bin_idx, n_bins)
    dpr_curves = torch.sqrt(num / (den + 1e-12))

    crossing_freqs = _dpr_crossing_frequency(
        dpr_curves, freqs, threshold=dpr_threshold,
        min_consecutive_above=min_consecutive_above,
    )

    if return_shifts_and_curves:
        best_idx = crossing_freqs.argmax(dim=1)   # higher crossing frequency = better match
        shifts = torch.stack([_gather_best(best_dy, best_idx),
                               _gather_best(best_dx, best_idx)], dim=1)
        return crossing_freqs, dpr_curves, freqs, best_idx, shifts
    return crossing_freqs


def structural_similarity(
    images: torch.Tensor,      # (N, H, W)
    templates: torch.Tensor,   # (M, H, W)
    mask: torch.Tensor,        # (H, W)
    max_shift: int,
    win_size: int = 7,
    gaussian_sigma: Optional[float] = None,
    normalization: str = "zscore",
    data_range: Optional[float] = None,
    k1: float = 0.01,
    k2: float = 0.03,
    mask_threshold: float = 0.5,
    template_chunk: Optional[int] = None,
    return_shifts_and_local_maps: bool = False,
    precomputed_shifts: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
):
    """
    Mean structural similarity index (SSIM) between every image and every
    template, at the shift that maximizes the masked NCC.

    Shifts come from `masked_ncc_max_shift` (same convention,
    template(y, x) ~= image(y + dy, x + dx)) so the alignment is identical
    to `fourier_ring_correlation` / `differential_phase_residual` and can be
    shared via `precomputed_shifts`.

    Unlike the correlation-based scores in this module, SSIM is *not*
    invariant to the dynamic range of its inputs: its stabilizing constants
    C1 = (k1 * L)^2 and C2 = (k2 * L)^2 are defined relative to a data range
    L, and 2D class averages and reference projections generally have
    completely different scales. Both are therefore renormalized here (see
    `normalization`) using statistics taken only from inside the mask, and
    `data_range` refers to that *post-normalization* range. Two further
    consequences of that choice: the score is invariant to any affine
    rescaling of either input (so it cannot be gamed by scaling), but it is
    *not* invariant to contrast inversion -- a template whose density
    polarity is flipped relative to the class averages will score near zero
    or negative, so make sure polarity matches before calling this.

    The mask is used as a hard region selector (`mask > mask_threshold`),
    not as a multiplicative weight: multiplying by a soft falloff would
    suppress local contrast near the mask edge and depress SSIM there for
    reasons that have nothing to do with the template. The reported score is
    the mean of the local SSIM map over the pixels whose entire sliding
    window lies inside that region (an erosion of the support by
    win_size // 2), so no window ever mixes masked and unmasked pixels.

    Caveat on interpreting the mean: unlike an FRC/DPR crossing frequency,
    a mean SSIM is diluted by however much featureless solvent the mask
    encloses -- windows sitting on flat background compare noise to noise
    and score near 0 (or near 1 if C2 dominates), regardless of how well the
    particle itself matches. In practice this means absolute values are only
    comparable between pairs that share a mask and a similar particle
    footprint, and that templates whose projection is more compact (or sits
    further from the mask center) are penalized relative to ones that fill
    the mask. A mask cut close to the particle, and `sim_maps` for a
    localized look at where a template agrees, both mitigate this.

    Parameters
    ----------
    images : (N, H, W) input images (e.g. Relion 2D class averages).
    templates : (M, H, W) candidate templates (e.g. projections).
    mask : (H, W) shared soft/hard mask in the common box frame.
    max_shift : maximum absolute integer shift (pixels) searched in y and x;
        ignored if `precomputed_shifts` is given.
    win_size : odd side length (pixels) of the sliding window. Small windows
        (5-7) reward fine detail and punish small residual misalignments;
        large windows (11-15) measure coarser envelope/shape agreement but
        erode more of the scored region away from the mask edge.
    gaussian_sigma : None (default) for a uniform box window; a float for a
        Gaussian window of that sigma (Wang et al. use win_size=11,
        sigma=1.5), which avoids the blocky artifacts of a box window.
    normalization : "zscore" (default) or "minmax"; see
        `_normalize_in_support`. Images are normalized per image-template
        pair (the shift changes which pixels fall inside the mask) and
        templates once each.
    data_range : L in the C1/C2 definitions, in post-normalization units.
        Defaults to 6.0 for "zscore" (a nominal +-3 sigma span) and 1.0 for
        "minmax". Larger L means larger stabilizers, i.e. flat low-variance
        regions are scored as "similar" more readily.
    k1, k2 : standard SSIM constants (0.01, 0.03).
    mask_threshold : mask value above which a pixel counts as inside the
        support.
    template_chunk : if set, templates are processed in blocks of this many
        at a time. SSIM needs several (N, chunk, H, W) intermediates, so
        this bounds peak memory for large template banks at no cost in the
        result.
    return_shifts_and_local_maps : if True, also return the per-pair local
        SSIM maps, the best template index, and the shifts of the winning
        template.

    Returns
    -------
    mssim     : (N, M)         mean SSIM inside the (eroded) mask region;
                               higher is better, 1.0 is identical.
                               Sole return unless return_shifts_and_local_maps.
    sim_maps  : (N, M, H, W)   local SSIM maps, zeroed outside the scored region
    best_idx  : (N,)           index of the highest-scoring template per image
    shifts    : (N, 2)         (dy, dx) of each image's best-scoring template
    """
    N, H, W = images.shape
    M = templates.shape[0]
    device, dtype = images.device, images.dtype

    # Validate up front, before the (expensive) shift search.
    if win_size % 2 == 0 or win_size < 3:
        raise ValueError(f"win_size must be an odd integer >= 3, got {win_size}.")
    if normalization not in ("zscore", "minmax"):
        raise ValueError(f"normalization must be 'zscore' or 'minmax', got {normalization!r}.")

    support = mask > mask_threshold                    # (H, W) bool
    support_f = support.to(dtype)
    n_support = support_f.sum()
    if n_support == 0:
        raise ValueError(f"No mask pixel exceeds mask_threshold={mask_threshold}.")

    valid = _window_valid_region(support, win_size)    # (H, W) bool
    n_valid = valid.sum()
    if n_valid == 0:
        raise ValueError(
            f"win_size={win_size} leaves no pixel whose window lies entirely "
            f"inside the mask; use a smaller window or a larger mask."
        )
    valid_f = valid.to(dtype)

    kernel, cov_norm = _ssim_window(win_size, gaussian_sigma, device, dtype)

    if precomputed_shifts is None:
        # masked_ncc_max_shift issues the mask/search-range warning itself
        _, _, best_dy, best_dx = masked_ncc_max_shift(
            images, templates, mask, max_shift, return_shifts=True
        )
    else:
        if not verify_mask_exceeds_search(mask, max_shift):
            print("Warning: Mask may be clipped during translational search")
        best_dy, best_dx = precomputed_shifts

    if data_range is None:
        data_range = 6.0 if normalization == "zscore" else 1.0
    C1 = (k1 * data_range) ** 2
    C2 = (k2 * data_range) ** 2

    # Template statistics don't depend on the image, so compute them once.
    tmpl = _normalize_in_support(templates * support_f, support, n_support, normalization)
    uy_all = _separable_window_filter(tmpl, kernel)                       # (M, H, W)
    vy_all = cov_norm * (_separable_window_filter(tmpl ** 2, kernel) - uy_all ** 2)

    chunk = M if template_chunk is None else max(1, int(template_chunk))
    mssim = images.new_empty((N, M))
    sim_maps = images.new_empty((N, M, H, W)) if return_shifts_and_local_maps else None

    for start in range(0, M, chunk):
        stop = min(start + chunk, M)
        m = stop - start

        # (N, m, H, W); zeroed outside the support and outside the shifted frame
        x = _align_images_to_pairs(images, best_dy[:, start:stop], best_dx[:, start:stop], support_f)
        x = _normalize_in_support(x, support, n_support, normalization)

        x_flat = x.reshape(N * m, H, W)
        xy_flat = (x * tmpl[start:stop]).reshape(N * m, H, W)   # (m,H,W) broadcasts over N

        ux = _separable_window_filter(x_flat, kernel).reshape(N, m, H, W)
        uxx = _separable_window_filter(x_flat ** 2, kernel).reshape(N, m, H, W)
        uxy = _separable_window_filter(xy_flat, kernel).reshape(N, m, H, W)

        uy = uy_all[start:stop]        # (m, H, W), broadcasts over the image axis
        vy = vy_all[start:stop]
        vx = cov_norm * (uxx - ux ** 2)
        vxy = cov_norm * (uxy - ux * uy)

        s_map = (((2 * ux * uy + C1) * (2 * vxy + C2)) /
                 ((ux ** 2 + uy ** 2 + C1) * (vx + vy + C2)))
        s_map = s_map * valid_f

        mssim[:, start:stop] = s_map.sum(dim=(-2, -1)) / n_valid
        if sim_maps is not None:
            sim_maps[:, start:stop] = s_map

    best_idx = mssim.argmax(dim=1)

    if return_shifts_and_local_maps:
        shifts = torch.stack([_gather_best(best_dy, best_idx),
                               _gather_best(best_dx, best_idx)], dim=1)
        return mssim, sim_maps, best_idx, shifts
    return mssim
