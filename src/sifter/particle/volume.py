import numpy as np
import torch
import torch.nn.functional as F


### NumPy implementations

def cosine_taper_mask(shape, taper_fraction=0.1):
    """
    Generate a soft (cosine-tapered) mask for a 3D volume that
    tapers smoothly to zero at the edges.

    Parameters
    ----------
    shape : tuple of int
        (D, H, W) size of the volume.
    taper_fraction : float
        Fraction of each axis's own length used for the taper region
        on each side (independently computed per axis).

    Returns
    -------
    mask : np.ndarray
        Array of shape `shape` with values in [0, 1].
    """
    D, H, W = shape

    def axis_taper(n, frac):
        taper = np.ones(n)
        width = max(1, int(round(n * frac)))
        width = min(width, n // 2)
        if width > 0:
            ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, width)))
            taper[:width] = ramp
            taper[-width:] = ramp[::-1]
        return taper

    tz = axis_taper(D, taper_fraction)
    ty = axis_taper(H, taper_fraction)
    tx = axis_taper(W, taper_fraction)

    mask = tz[:, None, None] * ty[None, :, None] * tx[None, None, :]
    return mask


def pad_volume(volume, pad_factor):
    """
    Pads a volume with zeros by a given pad_factor.
    
    Parameters
    ----------
    volume : np.ndarray, volume to pad
    pad_factor : float, fraction of each dimension's size to pad on each side.
    
    Returns
    -------
    np.ndarray, zero-padded volume.
    """
    volume = np.asarray(volume)
    ndim = volume.ndim
    
    pad_factors = [pad_factor] * ndim   
    pad_width = []
    for dim_size, pf in zip(volume.shape, pad_factors):
        pad_amount = int(round(dim_size * pf))
        pad_width.append((pad_amount, pad_amount))
    
    return np.pad(volume, pad_width, mode='constant', constant_values=0)


def _resize_fourier(ftvol, new_shape):
    """
    Center-crop or zero-pad a Fourier-space array (already fftshifted, DC
    at the geometric center) to `new_shape`, axis by axis.
    """
    old_shape = ftvol.shape
    result = np.zeros(new_shape, dtype=complex)

    slices_old = []
    slices_new = []
    for old_n, new_n in zip(old_shape, new_shape):
        if new_n <= old_n:
            # Downsampling this axis: crop the center (keep low frequencies)
            start_old = (old_n - new_n) // 2
            slices_old.append(slice(start_old, start_old + new_n))
            slices_new.append(slice(0, new_n))
        else:
            # Upsampling this axis: pad with zeros around the center
            start_new = (new_n - old_n) // 2
            slices_new.append(slice(start_new, start_new + old_n))
            slices_old.append(slice(0, old_n))

    result[tuple(slices_new)] = ftvol[tuple(slices_old)]
    return result


def _center_crop(arr, new_shape):
    """Center-crop `arr` down to `new_shape` (per-axis, clipped to bounds)."""
    slices = []
    for old_n, new_n in zip(arr.shape, new_shape):
        new_n = min(new_n, old_n)
        start = max((old_n - new_n) // 2, 0)
        slices.append(slice(start, start + new_n))
    return arr[tuple(slices)]


def fourier_resample(
    volume: np.ndarray,
    pixel_size_in: float,
    pixel_size_out: float,
    pad_factor: float=2,
    taper_fraction: float=0.1,
) -> np.ndarray:
    """
    Fourier-based up/downsampling of a 3D volume to change its (isotropic)
    pixel size from `pixel_size_in` to `pixel_size_out`.

    The volume is optionally zero-padded and/or apodized with a cosine
    taper mask before transforming, to reduce ripple/edge artifacts from
    the implicit periodic boundary assumed by the FFT. The Fourier
    spectrum is then cropped (downsampling) or zero-padded (upsampling)
    around its center to the new grid size, and inverse transformed.
    If padding was applied, the corresponding (rescaled) border is
    stripped back off at the end so the returned volume corresponds to
    the resampled version of the original, unpadded volume.

    Parameters
    ----------
    volume : np.ndarray
        Input 3D array (D, H, W). Does not need to be cubic.
    pixel_size_in : float
        Pixel/voxel size of the input volume (e.g. Angstrom/pixel).
    pixel_size_out : float
        Desired pixel/voxel size of the output volume, same units as
        `pixel_size_in`.
    pad_factor : float, optional
        Fraction of each dimension's size to pad on each side, passed to
        `pad_volume`. Default 0.1.
    taper_fraction : float, optional
        Taper fraction passed to `cosine_taper_mask`. Default 0.1.

    Returns
    -------
    np.ndarray
        Resampled, real-valued volume with voxel size `pixel_size_out`.
        Its shape is approximately
        `round(orig_shape * pixel_size_in / pixel_size_out)`.
    """
    volume = np.asarray(volume)
    orig_shape = volume.shape
    scale = pixel_size_in / pixel_size_out  # >1 => upsampling, <1 => downsampling

    # --- Optional pre-processing: pad + soft mask ---
    working = volume.astype(np.float64, copy=True)
    if taper_fraction > 0:
        mask = cosine_taper_mask(working.shape, taper_fraction)
        working = working * mask
    if pad_factor > 0:
        working = pad_volume(working, pad_factor)
    working_shape = working.shape

    # --- Fourier transform ---
    ftvol = np.fft.fftshift(np.fft.fftn(working))

    # Target size for the (possibly padded) working volume
    new_working_shape = tuple(max(1, int(round(s * scale))) for s in working_shape)
    ftvol_resized = _resize_fourier(ftvol, new_working_shape)
    volume_resampled = np.real(np.fft.ifftn(np.fft.ifftshift(ftvol_resized)))

    # Rescale intensity to compensate for the change in number of voxels
    # (FFT/IFFT pair is not energy/amplitude-preserving under resizing).
    intensity_scale = np.prod(new_working_shape) / np.prod(working_shape)
    volume_resampled *= intensity_scale

    # --- Strip back off the (rescaled) padding, if any ---
    if pad_factor > 0:
        new_orig_shape = tuple(max(1, int(round(s * scale))) for s in orig_shape)
        volume_resampled = _center_crop(volume_resampled, new_orig_shape)

    return volume_resampled

### pytorch implementations

import numpy as np
import torch
import torch.nn.functional as F


def cosine_taper_mask_torch(shape, taper_fraction=0.1, device='cpu', dtype=torch.float32):
    """
    Create a soft (cosine) mask that tapers to zero at the edges.
    (unchanged)
    """
    D, H, W = shape
    widths = [max(1, int(round(taper_fraction * n))) for n in (D, H, W)]

    def _axis_taper(n, width):
        taper = torch.ones(n, device=device, dtype=dtype)
        width = min(width, n // 2)
        if width > 0:
            ramp = 0.5 * (1 - torch.cos(torch.linspace(0, np.pi, width, device=device, dtype=dtype)))
            taper[:width] = ramp
            taper[-width:] = ramp.flip(0)
        return taper

    tz = _axis_taper(D, widths[0])
    ty = _axis_taper(H, widths[1])
    tx = _axis_taper(W, widths[2])

    mask = tz.view(D, 1, 1) * ty.view(1, H, 1) * tx.view(1, 1, W)
    return mask


def pad_volume_torch(volume, pad_factor):
    """
    Pad the input volume, fractionally symmetric.
    (unchanged)
    """
    D, H, W = volume.shape[-3:]
    pd = int(round(D * pad_factor))
    ph = int(round(H * pad_factor))
    pw = int(round(W * pad_factor))

    vol_padded = F.pad(volume, (pw, pw, ph, ph, pd, pd), mode='constant', value=0)
    return vol_padded, (pd, ph, pw)


def _crop_or_pad_wrapped_axis(out, axis, cur, tgt):
    """
    Crop or zero-pad a single axis of an *unshifted* (wrapped, "fftfreq-ordered")
    FFT tensor to length `tgt`, preserving low/high-frequency wrap-around structure.

    In unshifted layout, index 0 is the DC term, indices 1..n//2 are positive
    frequencies, and the remaining indices are negative frequencies (wrapping
    around from the end). To crop or pad while keeping frequencies aligned with
    DC at index 0, we need to keep a contiguous block from the start (low + some
    positive freqs) and a contiguous block from the end (negative freqs), and
    either drop or insert zeros in the middle (highest-frequency region).
    """
    if tgt == cur:
        return out

    if tgt < cur:
        # Cropping: keep ceil(tgt/2) from the start (DC + positive freqs)
        # and floor(tgt/2) from the end (negative freqs).
        n_low = (tgt + 1) // 2
        n_high = tgt - n_low

        low_part = out.narrow(axis, 0, n_low)
        if n_high > 0:
            high_part = out.narrow(axis, cur - n_high, n_high)
            out = torch.cat([low_part, high_part], dim=axis)
        else:
            out = low_part
        return out
    else:
        # Padding: keep ceil(cur/2) from the start, floor(cur/2) from the end,
        # insert zeros in between to reach length tgt.
        n_low = (cur + 1) // 2
        n_high = cur - n_low
        pad_total = tgt - cur

        low_part = out.narrow(axis, 0, n_low)
        high_part = out.narrow(axis, n_low, n_high) if n_high > 0 else None

        zeros_shape = list(out.shape)
        zeros_shape[axis] = pad_total
        zeros = torch.zeros(zeros_shape, dtype=out.dtype, device=out.device)

        parts = [low_part, zeros]
        if high_part is not None:
            parts.append(high_part)
        out = torch.cat(parts, dim=axis)
        return out


def _crop_or_pad_rfft_torch(fft_vol, target_shape, last_dim_orig_size, last_dim_target_size):
    """
    Crop or zero-pad an *unshifted* rfftn-output volume to a target shape.

    fft_vol: complex tensor from rfftn, shape (..., D, H, W_half) where
             W_half = last_dim_orig_size // 2 + 1
    target_shape: target (D, H, W) shape for the two full (non-halved) dims;
                  only the D and H entries are used for wrap-around crop/pad.
    last_dim_orig_size: original (full, pre-rfft) size of last dim
    last_dim_target_size: target (full, pre-irfft) size of last dim
    """
    out = fft_vol

    # Handle the two full (non-halved) axes with wrap-around crop/pad.
    current_shape = out.shape[-3:]
    for dim in range(2):  # only D (-3) and H (-2) axes are "full" in rfftn output
        axis = -3 + dim
        cur = current_shape[dim]
        tgt = target_shape[dim]
        out = _crop_or_pad_wrapped_axis(out, axis, cur, tgt)

    # Handle the last (halved, rfft) axis: it only contains frequencies
    # 0..n//2, no negative frequencies, so we just truncate or zero-pad at the end.
    cur_w_half = out.shape[-1]
    tgt_w_half = last_dim_target_size // 2 + 1

    if tgt_w_half < cur_w_half:
        out = out.narrow(-1, 0, tgt_w_half)
    elif tgt_w_half > cur_w_half:
        pad_amount = tgt_w_half - cur_w_half
        # F.pad on complex tensors: pad real/imag separately or use F.pad directly
        # (F.pad supports complex tensors in recent torch versions via view_as_real)
        out = F.pad(out, (0, pad_amount), mode='constant', value=0)

    return out


def _center_crop_torch(vol, new_shape):
    """Center-crop `vol`'s last 3 dims down to `new_shape` (clipped to bounds)."""
    current_shape = vol.shape[-3:]
    slices = [slice(None)] * (vol.dim() - 3)
    for old_n, new_n in zip(current_shape, new_shape):
        new_n = min(new_n, old_n)
        start = max((old_n - new_n) // 2, 0)
        slices.append(slice(start, start + new_n))
    return vol[tuple(slices)]


def fourier_resample_torch(
    volume: torch.Tensor,
    pixel_size_in: float,
    pixel_size_out: float,
    pad_factor: float = 2,
    taper_fraction: float = 0.1,
) -> torch.Tensor:
    """
    Perform Fourier resampling of a volume to change its pixel size.

    Memory-optimized version:
    - Uses rfftn/irfftn instead of fftn/ifftn (real input -> ~half the memory).
    - Avoids materializing a full fftshift-ed copy of the (largest) FFT tensor;
      crop/pad is done directly on the unshifted, wrapped-frequency layout.

    Parameters
    ----------
    volume: tensor of shape (D, H, W), isotropic pixel size, not necessarily cubic
    pixel_size_in: input pixel size (isotropic)
    pixel_size_out: desired output pixel size (isotropic)
    pad_factor: fraction of each dimension to zero-pad on each side before FFT
    taper_fraction: fraction of each axis to taper with a cosine mask before FFT

    Returns
    -------
    resampled volume: tensor with new shape corresponding to pixel_size_out
    """
    device = volume.device
    dtype = volume.dtype

    orig_shape = volume.shape[-3:]

    # Apply cosine taper mask to reduce edge artifacts
    mask = cosine_taper_mask_torch(orig_shape, taper_fraction=taper_fraction, device=device, dtype=dtype)
    tapered_volume = volume * mask
    del mask

    # Zero-pad the volume
    vol_padded, (pd, ph, pw) = pad_volume_torch(tapered_volume, pad_factor)
    del tapered_volume
    padded_shape = vol_padded.shape[-3:]

    # Compute target padded shape based on pixel size ratio
    scale = pixel_size_in / pixel_size_out
    target_padded_shape = tuple(
        max(1, int(round(n * scale))) for n in padded_shape
    )

    # Use float32 for FFT if higher precision isn't needed (halves memory vs float64)
    compute_dtype = torch.float32 if dtype != torch.float64 else torch.float64
    if vol_padded.dtype != compute_dtype:
        vol_padded = vol_padded.to(compute_dtype)

    # Real-input FFT: only computes non-redundant half along last dim (~2x memory savings)
    vol_fft = torch.fft.rfftn(vol_padded, dim=(-3, -2, -1))
    last_dim_orig_size = padded_shape[-1]
    del vol_padded

    # Crop/pad directly on unshifted rfft output -- avoids allocating a full
    # shifted copy of the (largest) complex tensor.
    vol_fft_resized = _crop_or_pad_rfft_torch(
        vol_fft,
        target_padded_shape,
        last_dim_orig_size=last_dim_orig_size,
        last_dim_target_size=target_padded_shape[-1],
    )
    del vol_fft

    # Inverse real FFT to get resampled volume in real space
    vol_resampled_padded = torch.fft.irfftn(
        vol_fft_resized, s=target_padded_shape, dim=(-3, -2, -1)
    )
    del vol_fft_resized

    # Scale intensity to preserve overall magnitude (accounting for change in number of voxels)
    scale_factor = np.prod(target_padded_shape) / np.prod(padded_shape)
    vol_resampled_padded = vol_resampled_padded * scale_factor

    # Strip back off the (rescaled) padding, if any
    if pad_factor > 0:
        new_orig_shape = tuple(max(1, int(round(s * scale))) for s in orig_shape)
        vol_resampled = _center_crop_torch(vol_resampled_padded, new_orig_shape)
    else:
        vol_resampled = vol_resampled_padded

    return vol_resampled.to(dtype)
