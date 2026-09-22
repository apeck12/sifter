import warnings
import torch
import numpy as np
import torch.nn.functional as F
from importlib.resources import files
from scipy.spatial.transform import Rotation
import sifter.dataio.mrc as mrc
import sifter.particle.symmetry as symmetry
from sifter.particle.rotation import (
    batch_rotate_grid_sample_chunked,
    per_rotation_projection,
    xyz_matrices_to_zyx,
)
from copick_torch.filters.downsample import FourierRescale3D


def relion_soft_circular_mask(
    box_size: int,
    particle_diameter_A: float,
    angpix: float,
    width_mask_edge_px: float = 5.0,
    device=None,
) -> torch.Tensor:
    """
    Reproduce RELION's soft circular ("raised cosine") mask, as applied
    to individual particles (and thus to the resulting class averages)
    during Class2D/Class3D and refinement jobs. See src/mask.cpp,
    `softMaskOutsideMap`.

    Parameters
    ----------
    box_size : int
        Side length of the (square) image, in pixels.
    particle_diameter_A : float
        The `--particle_diameter` value (Angstroms) used for the
        Class2D job (check the job's note.txt / run.job if unsure).
    angpix : float
        Pixel size (Angstrom/pixel) of the images the mask applies to
        (should match self.angpix / the class-average pixel size).
    width_mask_edge_px : float, optional
        Width, in pixels, of the cosine taper. RELION's default is 5
        pixels (`--width_mask_edge`), unless overridden in the job's
        command line.
    device : torch.device, optional

    Returns
    -------
    mask : torch.Tensor, shape (box_size, box_size), values in [0, 1].
    """
    radius_px = (particle_diameter_A / 2.0) / angpix
    radius_p_px = radius_px + width_mask_edge_px

    # RELION/Xmipp-style centered coordinates: origin at box_size // 2
    coords = torch.arange(box_size, device=device, dtype=torch.float32) - box_size // 2
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    r = torch.sqrt(xx ** 2 + yy ** 2)

    mask = torch.ones_like(r)
    mask[r > radius_p_px] = 0.0

    taper = (r >= radius_px) & (r <= radius_p_px)
    mask[taper] = 0.5 + 0.5 * torch.cos(
        np.pi * (r[taper] - radius_px) / width_mask_edge_px
    )

    return mask


def radial_average(
    image: torch.Tensor,
    center: tuple[float, float] | None = None,
    bin_width_px: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute the radial average profile of a 2D image (or a batch of
    images), using the same centered-coordinate convention as
    `relion_soft_circular_mask` (origin at box_size // 2).

    Parameters
    ----------
    image : torch.Tensor
        Shape (H, W) for a single image, or (N, H, W) for a batch
        (e.g. all class averages, profiled independently).
    center : tuple of (float, float), optional
        (y, x) pixel coordinates to measure radius from. Defaults to
        (H // 2, W // 2), matching RELION/Xmipp's origin convention.
    bin_width_px : float, optional
        Width of each radial bin, in pixels. Default: 1 px.

    Returns
    -------
    radii : torch.Tensor, shape (n_bins,)
        Center of each radial bin, in pixels.
    profile : torch.Tensor, shape (n_bins,) or (N, n_bins)
        Mean pixel value within each radial bin.
    """
    squeeze_output = False
    if image.dim() == 2:
        image = image.unsqueeze(0)
        squeeze_output = True

    n, h, w = image.shape
    device = image.device

    if center is None:
        cy, cx = h // 2, w // 2
    else:
        cy, cx = center

    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32) - cy,
        torch.arange(w, device=device, dtype=torch.float32) - cx,
        indexing="ij",
    )
    r = torch.sqrt(xx ** 2 + yy ** 2)
    r_bin_idx = torch.floor(r / bin_width_px).long().flatten()
    n_bins = int(r_bin_idx.max().item()) + 1

    counts = torch.zeros(n_bins, device=device)
    counts.scatter_add_(
        0, r_bin_idx, torch.ones_like(r_bin_idx, dtype=torch.float32)
    )
    counts = counts.clamp(min=1)

    image_flat = image.reshape(n, -1)
    profile = torch.zeros((n, n_bins), device=device, dtype=image.dtype)
    idx_expanded = r_bin_idx.unsqueeze(0).expand(n, -1)
    profile.scatter_add_(1, idx_expanded, image_flat)
    profile = profile / counts.unsqueeze(0)

    radii = (torch.arange(n_bins, device=device, dtype=torch.float32) + 0.5) * bin_width_px

    if squeeze_output:
        profile = profile[0]

    return radii, profile


def verify_mask_exceeds_search(mask:torch.Tensor, max_width:int, mask_zero_tol: float=1e-6):
    """
    Confirm that the outer region of the mask (zero-valued pixels)
    is large enough to accommodate the translational search range.

    The margin is measured along y/x -- from the outermost non-zero radius
    of the mask out to the edge of the *inscribed* circle, min(H, W) // 2 --
    because that is the direction in which a shifted mask first runs out of
    box. Measuring instead to the corner (the largest radius the radial
    profile reaches, ~0.707 * box) would overstate the available margin by
    ~40% and green-light searches that clip.
    """
    radii, profile = radial_average(mask)
    nonzero = profile.abs() >= mask_zero_tol
    mask_edge = radii[nonzero].max() if nonzero.any() else radii.new_zeros(())
    margin = min(mask.shape[-2:]) // 2 - mask_edge
    return bool(margin > max_width)


def estimate_density_threshold(
    volume: torch.Tensor,
    n_sigma_background: float = 5.0,
    density_threshold: float | None = None,
) -> float:
    """
    Estimate a density threshold separating "signal" (particle) voxels
    from background/solvent noise, shared by both the mask-fit check
    and the centering check.
    """
    if density_threshold is not None:
        return density_threshold

    d, h, w = volume.shape
    device = volume.device
    zz, yy, xx = torch.meshgrid(
        torch.arange(d, device=device, dtype=torch.float32) - d // 2,
        torch.arange(h, device=device, dtype=torch.float32) - h // 2,
        torch.arange(w, device=device, dtype=torch.float32) - w // 2,
        indexing="ij",
    )
    r = torch.sqrt(xx ** 2 + yy ** 2 + zz ** 2)
    background_shell = r > (min(d, h, w) / 2 * 0.9)
    background_vals = volume[background_shell]
    bg_mean = background_vals.mean()
    bg_std = background_vals.std()

    if bg_std < 1e-6 * volume.abs().max():
        return (0.01 * volume.max()).item()
    return (bg_mean + n_sigma_background * bg_std).item()


def shift_volume_fourier(volume: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """
    Sub-pixel shift a 3D volume by `shift` = (dz, dy, dx) pixels, using
    the Fourier shift theorem. Positive shift moves density in the
    +z/+y/+x direction.
    """
    d, h, w = volume.shape
    device = volume.device

    vol_fft = torch.fft.fftn(volume.to(torch.complex64))
    fz = torch.fft.fftfreq(d, device=device)
    fy = torch.fft.fftfreq(h, device=device)
    fx = torch.fft.fftfreq(w, device=device)
    zz, yy, xx = torch.meshgrid(fz, fy, fx, indexing="ij")

    phase = torch.exp(
        -2j * np.pi * (zz * shift[0] + yy * shift[1] + xx * shift[2])
    )
    shifted = torch.fft.ifftn(vol_fft * phase).real
    return shifted


def check_and_center_volume(
    volume: torch.Tensor,
    ref_volume_name: str,
    max_offset_fraction: float = 0.05,
    n_sigma_background: float = 5.0,
    density_threshold: float | None = None,
    recenter: bool = True,
) -> tuple[torch.Tensor, dict]:
    """
    Check whether the density in `volume` is centered on the box
    center (using the same centered-coordinate convention as
    `relion_soft_circular_mask` and `check_particle_fits_in_mask`).
    If the intensity-weighted centroid is offset from the geometric
    center by more than `max_offset_fraction` of the corresponding box
    dimension (default 5%), a warning is issued. If `recenter` is
    True (default), the volume is also re-centered via a sub-pixel
    Fourier-domain shift; if False, only the warning is issued and the
    volume is returned unchanged, allowing the caller to inspect or
    exclude flagged volumes manually.

    Parameters
    ----------
    volume : torch.Tensor
        3D density map, shape (D, H, W).
    ref_volume_name : str
        Identifier (e.g. file path) used in warning messages.
    max_offset_fraction : float, optional
        Fraction of each box dimension beyond which the centroid
        offset triggers a warning (and, if enabled, re-centering).
        Default 0.05 (5%).
    n_sigma_background : float, optional
        Passed to `estimate_density_threshold` if `density_threshold`
        is not supplied.
    density_threshold : float, optional
        Overrides automatic background-based threshold estimation
        used to isolate "signal" voxels for the centroid calculation.
    recenter : bool, optional
        If True (default), volumes exceeding `max_offset_fraction`
        are re-centered via a sub-pixel Fourier shift. If False, only
        a warning is issued and the original volume is returned.

    Returns
    -------
    volume : torch.Tensor
        The (possibly re-centered) volume.
    info : dict with keys:
        'exceeds_threshold' (bool) -- whether the centroid offset
            exceeded max_offset_fraction, regardless of `recenter`.
        'was_centered' (bool) -- whether a shift was actually applied.
        'offset_px' (dz, dy, dx before any centering, in pixels).
        'offset_fraction' (fractional offsets per axis).
    """
    d, h, w = volume.shape
    device = volume.device

    threshold = estimate_density_threshold(
        volume, n_sigma_background=n_sigma_background, density_threshold=density_threshold
    )
    signal_mask = volume > threshold

    if not torch.any(signal_mask):
        warnings.warn(
            f"[{ref_volume_name}] No voxels exceeded the density "
            f"threshold ({threshold:.4g}); cannot assess centering."
        )
        return volume, {
            "exceeds_threshold": False,
            "was_centered": False,
            "offset_px": (0.0, 0.0, 0.0),
            "offset_fraction": (0.0, 0.0, 0.0),
        }

    zz, yy, xx = torch.meshgrid(
        torch.arange(d, device=device, dtype=torch.float32) - d // 2,
        torch.arange(h, device=device, dtype=torch.float32) - h // 2,
        torch.arange(w, device=device, dtype=torch.float32) - w // 2,
        indexing="ij",
    )

    weights = volume[signal_mask]
    total_weight = weights.sum()
    offset_z = (zz[signal_mask] * weights).sum() / total_weight
    offset_y = (yy[signal_mask] * weights).sum() / total_weight
    offset_x = (xx[signal_mask] * weights).sum() / total_weight
    offset_px = torch.stack([offset_z, offset_y, offset_x])

    dims = torch.tensor([d, h, w], device=device, dtype=torch.float32)
    offset_fraction = torch.abs(offset_px) / dims

    exceeds_threshold = bool(torch.any(offset_fraction > max_offset_fraction))
    was_centered = False

    if exceeds_threshold:
        action = "Re-centering volume via sub-pixel Fourier shift." if recenter \
            else "Recentering disabled -- returning volume unmodified."
        warnings.warn(
            f"[{ref_volume_name}] Density centroid offset from box "
            f"center by (dz={offset_px[0]:.2f}, dy={offset_px[1]:.2f}, "
            f"dx={offset_px[2]:.2f}) px "
            f"({[f'{v * 100:.1f}%' for v in offset_fraction.tolist()]} "
            f"of box dims), exceeding the {max_offset_fraction * 100:.0f}% "
            f"threshold. {action}"
        )
        if recenter:
            volume = shift_volume_fourier(volume, shift=-offset_px)
            was_centered = True

    return volume, {
        "exceeds_threshold": exceeds_threshold,
        "was_centered": was_centered,
        "offset_px": tuple(offset_px.tolist()),
        "offset_fraction": tuple(offset_fraction.tolist()),
    }


def check_particle_fits_in_mask(
    volume: torch.Tensor,
    mask: torch.Tensor,
    ref_volume_name: str,
    n_sigma_background: float = 5.0,
    mass_fraction_warn_threshold: float = 0.05,
    density_threshold: float | None = None,
    mask_zero_tol: float = 1e-6,
) -> dict:
    """
    Check whether the density in `volume` (already rescaled to the
    class-average pixel size, but *before* cropping to the class-average
    box size) extends beyond the effective radius of `mask` -- the same
    soft circular mask (from `relion_soft_circular_mask`) that will be
    applied to this volume's projections downstream.
    """
    device = volume.device

    mask_size = mask.shape[-1]
    mask_center = mask_size // 2
    mask_coords = (
        torch.arange(mask_size, device=mask.device, dtype=torch.float32) - mask_center
    )
    myy, mxx = torch.meshgrid(mask_coords, mask_coords, indexing="ij")
    r_mask = torch.sqrt(mxx ** 2 + myy ** 2)
    inside_mask = mask > mask_zero_tol
    if not torch.any(inside_mask):
        raise ValueError("Provided mask is entirely zero; cannot determine its radius.")
    mask_radius_px = r_mask[inside_mask].max().item()

    d, h, w = volume.shape
    zz, yy, xx = torch.meshgrid(
        torch.arange(d, device=device, dtype=torch.float32) - d // 2,
        torch.arange(h, device=device, dtype=torch.float32) - h // 2,
        torch.arange(w, device=device, dtype=torch.float32) - w // 2,
        indexing="ij",
    )
    r = torch.sqrt(xx ** 2 + yy ** 2 + zz ** 2)

    threshold = estimate_density_threshold(
        volume, n_sigma_background=n_sigma_background, density_threshold=density_threshold
    )
    signal_mask = volume > threshold

    if not torch.any(signal_mask):
        warnings.warn(
            f"[{ref_volume_name}] No voxels exceeded the density "
            f"threshold ({float(threshold):.4g}); check that the volume "
            f"isn't empty, or supply an explicit density_threshold."
        )
        return {
            "fits": True,
            "signal_radius_px": 0.0,
            "mask_radius_px": mask_radius_px,
            "mass_fraction_outside": 0.0,
        }

    signal_radius_px = r[signal_mask].max().item()

    total_mass = volume[signal_mask].sum()
    outside_mask = signal_mask & (r > mask_radius_px)
    mass_outside = volume[outside_mask].sum()
    mass_fraction_outside = (
        (mass_outside / total_mass).item() if total_mass > 0 else 0.0
    )

    fits = signal_radius_px <= mask_radius_px

    if not fits and mass_fraction_outside > mass_fraction_warn_threshold:
        warnings.warn(
            f"[{ref_volume_name}] Density extends to a radius of "
            f"{signal_radius_px:.1f} px, beyond the effective mask "
            f"radius ({mask_radius_px:.1f} px). "
            f"~{mass_fraction_outside * 100:.2f}% of thresholded density "
            f"mass lies outside the mask and will be cropped/masked out "
            f"-- this species may be systematically under-scored "
            f"relative to others. Consider increasing particle_diameter "
            f"or excluding this volume from comparison."
        )

    return {
        "fits": fits,
        "signal_radius_px": signal_radius_px,
        "mask_radius_px": mask_radius_px,
        "mass_fraction_outside": mass_fraction_outside,
    }


def crop_or_pad_to_shape(tensor: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    """
    Symmetrically pad (zeros) or crop the trailing dimensions of
    `tensor` to match `target_shape`. One target size is given per
    trailing dimension, e.g. (box_size, box_size, box_size) for an
    isotropic 3D volume, or (box_size, box_size) for a 2D image.
    Handles the case where some trailing dimensions need padding while
    others simultaneously need cropping.
    """
    ndim = len(target_shape)

    # --- Padding step (any dims smaller than target) ---
    pad_widths = []  # built in reverse (last-dim-first) order, per F.pad convention
    for dim_offset in range(1, ndim + 1):
        current_size = tensor.shape[-dim_offset]
        target = target_shape[-dim_offset]
        if current_size < target:
            pad_total = target - current_size
            pad_left = pad_total // 2
            pad_right = pad_total - pad_left
        else:
            pad_left = pad_right = 0
        pad_widths.extend([pad_left, pad_right])

    if any(pad_widths):
        tensor = F.pad(tensor, pad_widths, mode='constant', value=0)

    # --- Cropping step (any dims larger than target) ---
    slices = [slice(None)] * (tensor.dim() - ndim)
    for dim_offset in range(ndim, 0, -1):
        current_size = tensor.shape[-dim_offset]
        target = target_shape[-dim_offset]
        if current_size > target:
            excess_total = current_size - target
            excess_left = excess_total // 2
            excess_right = excess_total - excess_left
            slices.append(slice(excess_left, current_size - excess_right))
        else:
            slices.append(slice(None))

    return tensor[tuple(slices)]


def flag_bad_classes(class_averages_t: torch.Tensor, mask: torch.Tensor, threshold: float=0.75):
    """
    Flag bad classes, in particular:
    1) empty classes, based on zero-values at all pixels
    2) classes from edge regions, based on significantly negative skew
    A mask is returned with 0 values indicating bad classes.
    """
    flat = class_averages_t.reshape(class_averages_t.shape[0], -1)
    nonzero_mask = ~(flat == 0).all(dim=1)
    medians = class_averages_t[:, mask.bool()].median(dim=1).values
    class_mask = (medians < threshold) * nonzero_mask
    return class_mask


def preprocess_volume(
    vol_path: str, angpix: float, target_shape_3d: tuple, 
    mask: torch.Tensor, max_offset_fraction: float = 0.05, 
    recenter: bool=True, vol_label: str=None, device: torch.device | None = None,
) -> torch.Tensor:
    """
    Preprocess a volume to the target pixel size, then center the 
    density and crop or pad to the correct dimensions as needed. 
    
    Parameters
    ----------
    vol_path: str
        path to the volume
    angpix: float
        pixel size of the class averages
    target_shape_3d: tuple
        target shape in 3d to crop/pad rescaled volume to
    mask: torch.Tensor
        soft circular mask applied to projections
    max_offset_fraction: float
        fraction of box dimension that triggers recentering
    recenter: bool
        if True, recenter density within the volume
    vol_label: str
        volume label, used if warnings occur
        
    Returns
    -------
    volume: torch.Tensor
        preprocessed volume
    """
    
    if vol_label is None:
        vol_label = vol_path
    
    # rescale volume to class average pixel size
    angpix_volume = mrc.get_voxel_size(vol_path)
    volume = torch.from_numpy(mrc.load_mrc(vol_path))
    fr3d = FourierRescale3D(angpix_volume, angpix)
    volume = fr3d.run(volume).to(device)

    # center if density is miscentered within volume
    volume, center_info = check_and_center_volume(
        volume, ref_volume_name=vol_label,
        max_offset_fraction=max_offset_fraction,
        recenter=recenter,
    )
    
    # emit warning if particle extends beyond mask, crop/pad as needed
    check_particle_fits_in_mask(volume, mask, ref_volume_name=vol_label)
    volume = crop_or_pad_to_shape(volume, target_shape_3d)
    
    return volume
    

def prepare_data(
    volume_info: list[tuple],
    class_averages: np.ndarray,
    angpix: float,
    particle_diameter_A: float,
    n_orient = 1000,
    device: torch.device | None = None,
    width_mask_edge_px: float = 5.0,
    recenter_volumes: bool = True,
    max_offset_fraction: float = 0.05,
) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """
    Generate projections for the input volumes. For each volume, the
    number of projections is adjusted based on the number of symmetry
    operations so that the sampling is equally fine for different sym
    groups. Return projections, the corresponding Euler angles, class 
    averages as a torch Tensor, and the soft circular mask.
    """
    box_size = class_averages.shape[1]
    target_shape_3d = (box_size, box_size, box_size)
    
    mask = relion_soft_circular_mask(
        box_size, particle_diameter_A, angpix,
        width_mask_edge_px=width_mask_edge_px, device=device,
    )

    class_averages_t = torch.from_numpy(class_averages).to(device)
    class_averages_t = class_averages_t * mask
    
    templates, rotations = {}, {}
    for entry in volume_info:
        vol_path, sym, label = entry
        volume = preprocess_volume(
            vol_path, angpix, target_shape_3d, mask, recenter=recenter_volumes, 
            max_offset_fraction=max_offset_fraction, vol_label=label, device=device,
        )
        
#        sym_file = files("sifter.particle.data") / f"expand_{sym}.star"
#        sym_ops = symmetry.generate_sym_ops(sym_file)
#        eulers = symmetry.random_orientations_asymmetric_unit(
#            max(20, int(n_orient / len(sym_ops))), sym, sym_ops=sym_ops, as_matrix=False)
        rng = np.random.default_rng()
        eulers = symmetry._sample_random_eulers(n_orient, rng)

        R_xyz = Rotation.from_euler('ZYZ', eulers, degrees=True).inv().as_matrix()
        R_xyz = torch.from_numpy(R_xyz).to(device=device, dtype=volume.dtype)
        R_zyx = xyz_matrices_to_zyx(R_xyz)
        
        projections = batch_rotate_grid_sample_chunked(
            volume, R_zyx, mode='bilinear', padding_mode='zeros',
            align_corners=True, reduce_fn=per_rotation_projection,
        )
        projections = projections * mask

        templates[label] = projections
        rotations[label] = eulers

    return templates, rotations, class_averages_t, mask
    
