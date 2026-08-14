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
    pad_factor: float=0.1,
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

def cosine_taper_mask_torch(shape, taper_fraction=0.1, device='cpu', dtype=torch.float32):
    """
    Create a soft (cosine) mask that tapers to zero at the edges.

    Parameters
    ----------
    shape: tuple of (D, H, W) for the volume
    taper_fraction: fraction of each axis's length for taper width 
    device: torch device
    dtype: torch dtype

    Returns
    -------
    mask: tensor of shape (D, H, W)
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
    
    Parameters
    ----------
    volume: tensor of shape (D, H, W)
    pad_factor: fraction of each dimension to pad on each side 
    
    Returns
    -------
    vol_padded: tensor, padded volume
    tuple, padding dimensions (pd, ph, pw) applied per side   
    """
    D, H, W = volume.shape[-3:]
    pd = int(round(D * pad_factor))
    ph = int(round(H * pad_factor))
    pw = int(round(W * pad_factor))
    
    # F.pad expects padding in reverse order: (W_left, W_right, H_left, H_right, D_left, D_right)
    vol_padded = F.pad(volume, (pw, pw, ph, ph, pd, pd), mode='constant', value=0)
    return vol_padded, (pd, ph, pw)


def _crop_or_pad_fft_torch(fft_vol, target_shape):
    """ Crop or zero-pad a (shifted) Fourier-space volume to a target shape. """
    current_shape = fft_vol.shape[-3:]
    out = fft_vol
    for dim, (cur, tgt) in enumerate(zip(current_shape, target_shape)):
        axis = -3 + dim
        if tgt < cur:
            # crop centered
            start = (cur - tgt) // 2
            out = out.narrow(axis, start, tgt)
        elif tgt > cur:
            # pad centered with zeros
            pad_total = tgt - cur
            pad_before = pad_total // 2
            pad_after = pad_total - pad_before
            pad_widths = [0, 0, 0, 0, 0, 0]  # (W_l, W_r, H_l, H_r, D_l, D_r)
            idx = (axis + 3) * 2  # map axis (-3,-2,-1) -> (0,1,2) then reverse order
            # F.pad pads dims in reverse order: last dim first
            pad_idx_map = {(-1): 0, (-2): 2, (-3): 4}
            base = pad_idx_map[axis]
            pad_widths[base] = pad_before
            pad_widths[base + 1] = pad_after
            out = F.pad(out, pad_widths, mode='constant', value=0)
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
    pad_factor: float = 0.1,
    taper_fraction: float = 0.1,
) -> torch.Tensor:
    """
    Perform Fourier resampling of a volume to change its pixel size.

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

    # Zero-pad the volume
    vol_padded, (pd, ph, pw) = pad_volume_torch(tapered_volume, pad_factor)
    padded_shape = vol_padded.shape[-3:]

    # Compute target padded shape based on pixel size ratio
    scale = pixel_size_in / pixel_size_out
    target_padded_shape = tuple(
        max(1, int(round(n * scale))) for n in padded_shape
    )

    # FFT of the padded volume
    vol_fft = torch.fft.fftshift(torch.fft.fftn(vol_padded, dim=(-3, -2, -1)), dim=(-3, -2, -1))
    vol_fft_resized = _crop_or_pad_fft_torch(vol_fft, target_padded_shape)

    # Inverse FFT to get resampled volume in real space
    vol_fft_resized = torch.fft.ifftshift(vol_fft_resized, dim=(-3, -2, -1))
    vol_resampled_padded = torch.fft.ifftn(vol_fft_resized, dim=(-3, -2, -1)).real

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
