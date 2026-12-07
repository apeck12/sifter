"""
Rigid alignment of cryo-EM / cryo-ET maps onto a common reference frame.

The pipeline is:

1. ``align_volume_to_reference``: a frequency-marching rigid registration
   (global orientation search at low resolution, then Powell refinement
   down a resolution ladder), with an optional roll about the symmetry axis
   for Cn/Dn particles.
2. ``refine_alignment_masked`` (optional second round): a local, optionally
   masked, refinement of the TOTAL transform from the raw map, so that the
   final map still costs only one resampling.
3. ``apply_rigid_transform``: one resampling of the raw map (and of its half
   maps / postprocessed map) under the composed transform.
4. ``rotate_particles``: the matching update of particle orientations in a
   Relion starfile.

Conventions
-----------
Volumes are (z, y, x) arrays. A rigid transform (R, t) acts as

    V'(x) = V(R^T (x - c) - t + c),   c = shape / 2.0,  t in ZYX voxels,

and maps the moving volume into the reference frame. The corresponding
matrix that is right-multiplied onto particle orientation matrices is given
by ``volume_to_particle_rotation``.
"""
import re

import numpy as np
import torch
import torch.nn.functional as F
import scipy.optimize
import scipy.ndimage
from scipy.spatial.transform import Rotation


def to_tensor(vol, device='cuda'):
    """
    Convert a numpy array into a contiguous tensor on the target device.
    
    Parameters
    ----------
    vol: (D,H,W) numpy array or array-like, the volume to convert
    device: 'cuda' or 'cpu'
    
    Returns
    -------
    (D,H,W) torch.float32 tensor on `device`
    """
    return torch.as_tensor(np.ascontiguousarray(vol), dtype=torch.float32, device=device)


def make_affine_grid(Rm, t, shape, device):
    """
    Build a batched sampling grid for F.grid_sample, using an explicit
    voxel-coordinate convention that exactly matches the scipy convention
    of apply_rigid_transform (center = shape/2.0), avoiding any reliance on
    F.affine_grid's own (align_corners) centering assumptions.
    Convention (matches apply_rigid_transform):
        x_in = R^T @ (x_out - c) - t + c
    where c = shape/2.0 (ZYX), t is ZYX voxel units.
    
    Parameters
    ----------
    Rm: (B,3,3) tensor of rotation matrices, ZYX voxel convention
    t: (B,3) tensor of translations in voxel units, ZYX order
    shape: tuple (D,H,W), the spatial shape of the volumes to be sampled
    device: 'cuda' or 'cpu'
    
    Returns
    -------
    grid: (B,D,H,W,3) tensor suitable for F.grid_sample, align_corners=True
    """    
    B = Rm.shape[0]
    D, H, W = shape
    c = torch.tensor([D, H, W], dtype=torch.float32, device=device) / 2.0

    # Build base output voxel-index grid, ZYX order, shape (D,H,W,3)
    zz, yy, xx = torch.meshgrid(
        torch.arange(D, dtype=torch.float32, device=device),
        torch.arange(H, dtype=torch.float32, device=device),
        torch.arange(W, dtype=torch.float32, device=device),
        indexing='ij'
    )
    coords_out = torch.stack([zz, yy, xx], dim=-1)  # (D,H,W,3), ZYX
    coords_out = coords_out - c  # centered

    Rinv = Rm.transpose(1, 2)  # (B,3,3), ZYX convention (matches rotate_volume)

    # x_in = R^T @ x_out - t   (centered coords)
    coords_out_flat = coords_out.reshape(1, -1, 3).expand(B, -1, -1)  # (B,N,3)
    coords_in = torch.einsum('bij,bnj->bni', Rinv, coords_out_flat) - t[:, None, :]
    coords_in = coords_in + c  # back to voxel-index coords
    coords_in = coords_in.reshape(B, D, H, W, 3)

    # normalize to [-1,1] for grid_sample, align_corners=True: idx=0 -> -1, idx=N-1 -> 1
    denom = torch.tensor([D - 1, H - 1, W - 1], dtype=torch.float32, device=device)
    coords_in_norm = 2.0 * coords_in / denom - 1.0

    # grid_sample expects grid channel order (x,y,z) matching input dims (W,H,D)
    grid = coords_in_norm[..., [2, 1, 0]]
    return grid


@torch.no_grad()
def batched_negative_correlation(vol_fixed_t, vol_moving_t, Rm_batch, t_batch=None, device='cuda'):
    """
    Compute the negative (z-score) cross-correlation between a fixed
    volume and a batch of candidate rigid transforms applied to a
    moving volume. Used as the objective for both coarse orientation
    search and fine registration refinement.
    
    Parameters
    ----------
    vol_fixed_t: (D,H,W) torch tensor, pre-uploaded to `device`
    vol_moving_t: (D,H,W) torch tensor, pre-uploaded to `device`
    Rm_batch: (B,3,3) tensor of rotation matrices, ZYX voxel convention
    t_batch: optional (B,3) tensor of translations in voxel units, ZYX
             order; defaults to zero translation if not provided
    device: 'cuda' or 'cpu'
    
    Returns
    -------
    (B,) tensor of negative correlation scores (lower is better match)
    """    
    B = Rm_batch.shape[0]
    D, H, W = vol_moving_t.shape
    if t_batch is None:
        t_batch = torch.zeros(B, 3, device=device, dtype=torch.float32)

    grid = make_affine_grid(Rm_batch, t_batch, (D, H, W), device)
    vol_in = vol_moving_t[None, None].expand(B, 1, D, H, W)
    rotated = F.grid_sample(vol_in, grid, mode='bilinear',
                             padding_mode='zeros', align_corners=True)[:, 0]
    del grid, vol_in

    a = vol_fixed_t
    a = (a - a.mean()) / (a.std() + 1e-8)
    a = a[None]

    b_mean = rotated.mean(dim=(1, 2, 3), keepdim=True)
    b_std = rotated.std(dim=(1, 2, 3), keepdim=True) + 1e-8
    b = (rotated - b_mean) / b_std

    corr = (a * b).sum(dim=(1, 2, 3))
    del rotated, b
    return -corr


def estimate_safe_batch_size(
    shape, device='cuda', dtype_bytes=4,
    mem_fraction=0.3, min_batch=1, max_batch=1024
):
    """
    Rough heuristic: estimate how many volumes of `shape` we can afford
    to hold at once (rotated + grid + fixed broadcast), based on free
    GPU memory, and cap usage to a conservative fraction of it.
    
    Parameters
    ----------
    shape: tuple (D,H,W), the spatial shape of a single volume
    device: 'cuda' or 'cpu'; if 'cpu' or CUDA unavailable, returns max_batch
    dtype_bytes: number of bytes per element (4 for float32)
    mem_fraction: fraction of free GPU memory to budget for this operation
    min_batch: minimum batch size to return
    max_batch: maximum batch size to return
    
    Returns
    -------
    int, an estimated safe batch size clipped to [min_batch, max_batch]
    """    
    if device == 'cpu' or not torch.cuda.is_available():
        return max_batch

    free_mem, total_mem = torch.cuda.mem_get_info()
    budget = free_mem * mem_fraction

    D, H, W = shape
    n_voxels = D * H * W
    # rotated volume + grid (3 floats/voxel) + misc overhead factor
    per_sample_bytes = dtype_bytes * n_voxels * (1 + 3) * 2.5  # fudge factor for grid_sample internals

    est = int(budget // per_sample_bytes)
    return int(np.clip(est, min_batch, max_batch))


# ===========================================================================
# Multi-resolution registration
# ===========================================================================
#
# A single orientation search followed by one full-resolution refinement works
# only when the correlation peak is broad. The convergence basin of a sharp
# map is roughly resolution / outer_radius, and a search over N random
# rotations only covers SO(3) to about 1.75 * (6*pi/N)^(1/3). Measured on
# the manuscript references:
#
#     particle  r_out     basin at full res   basin at 10 A   basin at 20 A
#     GroEL     146 A           1.7 deg          21.8 deg        >50 deg
#     50S       122 A           8.0 deg          >50 deg         >50 deg
#     30S       119 A          34.7 deg          34.7 deg        >50 deg
#
# N = 4000 covers to ~17 deg, so for GroEL at full resolution the search is
# off by an order of magnitude, and no affordable N fixes it -- covering a
# 1.7 deg basin needs several million orientations. The answer is to search
# where the basin is wide and then walk the resolution down, refining at each
# step, so every stage starts well inside the next one's basin.
#
# All functions share the centre convention c = shape/2.0, ZYX voxel units.
# ===========================================================================


def lowpass_volume(vol, resolution, apix, taper=0.15):
    """
    Low-pass a volume to a stated resolution with a cosine-tapered Fourier
    cutoff.

    A hard cutoff rings; the taper trades a little bandwidth for a much
    better behaved correlation surface, which is what the search actually
    cares about.

    Parameters
    ----------
    vol: (D,H,W) array
    resolution: cutoff in Angstrom; None returns the volume unchanged
    apix: pixel size in Angstrom
    taper: width of the cosine roll-off as a fraction of the cutoff frequency

    Returns
    -------
    low-pass filtered volume, same shape and dtype as the input
    """
    if resolution is None:
        return vol
    shape = vol.shape
    kz = np.fft.fftfreq(shape[0], d=apix)
    ky = np.fft.fftfreq(shape[1], d=apix)
    kx = np.fft.rfftfreq(shape[2], d=apix)
    k = np.sqrt(kz[:, None, None] ** 2 + ky[None, :, None] ** 2 + kx[None, None, :] ** 2)

    kc = 1.0 / float(resolution)
    k0, k1 = kc * (1.0 - taper), kc * (1.0 + taper)
    mask = np.ones_like(k)
    mask[k >= k1] = 0.0
    roll = (k > k0) & (k < k1)
    mask[roll] = 0.5 * (1.0 + np.cos(np.pi * (k[roll] - k0) / (k1 - k0)))

    out = np.fft.irfftn(np.fft.rfftn(vol) * mask, s=shape, axes=(0, 1, 2))
    return out.astype(vol.dtype, copy=False)


def density_center_of_mass(vol, threshold_sigma=1.0):
    """
    Centre of mass of the density above mean + threshold_sigma * std, in ZYX
    voxel coordinates relative to the box centre (shape/2.0).

    Used only to initialise the translation. It is deliberately not applied
    as a resampling: shifting the volume would cost an interpolation, and the
    centres of mass of an experimental map and a reference differ
    systematically anyway (disordered regions, solvent, masking), so this is
    a starting point and not an answer.
    """
    thr = vol.mean() + threshold_sigma * vol.std()
    m = vol > thr
    if not m.any():
        return np.zeros(3)
    idx = np.array(np.nonzero(m), dtype=float)
    w = vol[m].astype(float)
    com = (idx * w).sum(axis=1) / w.sum()
    return com - np.array(vol.shape) / 2.0


def _negcorr_single(vol_fixed_t, vol_moving_t, euler_xyz, t_zyx, device):
    """Objective shared by the refinement stages: negative correlation of the
    moving volume under one (rotation, translation)."""
    R = Rotation.from_euler('xyz', euler_xyz, degrees=True).as_matrix().astype(np.float32)
    Rm_t = torch.as_tensor(R[None], device=device)
    t_t = torch.as_tensor(np.asarray(t_zyx, dtype=np.float32)[None], device=device)
    return batched_negative_correlation(vol_fixed_t, vol_moving_t, Rm_t, t_t,
                                        device=device).item()


def coarse_orientation_search(
    vol_fixed, vol_moving, apix, resolution=30.0, n_samples=4000, top_k=8,
    t_init=None, device='cuda', seed=0, batch_size=None,
):
    """
    Global orientation search at a stated (low) resolution, with a fixed
    translation estimate rather than none.

    Differs from a plain downsampled search in two ways that matter. The volumes are
    low-pass filtered to `resolution` instead of merely downsampled, which is
    what widens the convergence basin enough for the sampling to find it; and
    a translation estimate is applied to every candidate, so a map that is
    off-centre does not have its orientation scores depressed. At a 30 A
    cutoff a residual shift of a few Angstrom is a small fraction of the
    resolution and has little effect, which is why a centre-of-mass estimate
    is sufficient here.

    Parameters
    ----------
    vol_fixed, vol_moving: (D,H,W) arrays
    apix: pixel size in Angstrom
    resolution: low-pass cutoff for the search, in Angstrom
    n_samples: number of random orientations
    top_k: number of candidates to return
    t_init: (3,) ZYX voxel translation applied to every candidate; defaults
        to the centre-of-mass difference
    device: 'cuda' or 'cpu'
    seed: random seed for orientation sampling

    Returns
    -------
    list of (score, R) tuples, best first, and the translation used
    """
    vf = lowpass_volume(vol_fixed, resolution, apix)
    vm = lowpass_volume(vol_moving, resolution, apix)
    if t_init is None:
        t_init = density_center_of_mass(vf) - density_center_of_mass(vm)
    t_init = np.asarray(t_init, dtype=np.float32)

    vol_fixed_t = to_tensor(vf, device)
    vol_moving_t = to_tensor(vm, device)
    if batch_size is None:
        batch_size = estimate_safe_batch_size(vol_moving_t.shape, device=device)
        if device == 'cpu':
            # estimate_safe_batch_size returns max_batch on CPU, which would be
            # tens of GB at a typical box size; budget ~2 GB instead
            batch_size = max(1, int(2e9 // (16 * int(np.prod(vol_moving_t.shape)))))

    Rm_all = Rotation.random(n_samples, random_state=seed).as_matrix().astype(np.float32)
    scores = np.empty(n_samples, dtype=np.float32)
    for i in range(0, n_samples, batch_size):
        chunk = Rm_all[i:i + batch_size]
        chunk_t = torch.as_tensor(chunk, device=device)
        t_t = torch.as_tensor(np.repeat(t_init[None], len(chunk), axis=0), device=device)
        scores[i:i + len(chunk)] = batched_negative_correlation(
            vol_fixed_t, vol_moving_t, chunk_t, t_t, device=device).cpu().numpy()
        del chunk_t, t_t
        if device != 'cpu':
            torch.cuda.empty_cache()

    del vol_fixed_t, vol_moving_t
    if device != 'cpu':
        torch.cuda.empty_cache()
    order = np.argsort(scores)[:top_k]
    return [(float(scores[j]), Rm_all[j]) for j in order], t_init


def refine_rigid_at_resolution(
    vol_fixed, vol_moving, apix, resolution, R_init, t_init=None,
    device='cuda', xtol=1e-4, ftol=1e-6,
):
    """
    Local Powell refinement of rotation and translation at one rung of the
    resolution ladder.

    Parameters
    ----------
    vol_fixed, vol_moving: (D,H,W) arrays, unfiltered
    apix: pixel size in Angstrom
    resolution: low-pass cutoff for this rung; None means full resolution
    R_init: (3,3) starting rotation
    t_init: (3,) starting ZYX voxel translation, default zero
    xtol, ftol: Powell tolerances. The defaults are tighter than scipy's
        because the last rung has to localise to a fraction of a degree if a
        map-to-model FSC is not to be limited by the alignment.

    Returns
    -------
    R, t, score
    """
    vf = lowpass_volume(vol_fixed, resolution, apix)
    vm = lowpass_volume(vol_moving, resolution, apix)
    vol_fixed_t = to_tensor(vf, device)
    vol_moving_t = to_tensor(vm, device)

    euler0 = Rotation.from_matrix(R_init).as_euler('xyz', degrees=True)
    t0 = np.zeros(3) if t_init is None else np.asarray(t_init, dtype=float)
    x0 = np.concatenate([euler0, t0])

    res = scipy.optimize.minimize(
        lambda p: _negcorr_single(vol_fixed_t, vol_moving_t, p[:3], p[3:], device),
        x0, method='Powell', options={'xtol': xtol, 'ftol': ftol},
    )

    del vol_fixed_t, vol_moving_t
    if device != 'cpu':
        torch.cuda.empty_cache()
    R = Rotation.from_euler('xyz', res.x[:3], degrees=True).as_matrix()
    return R, res.x[3:], float(res.fun)


def register_volumes_multires(
    vol_fixed, vol_moving, apix, schedule=(30.0, 10.0, None),
    n_coarse=4000, top_k=8, narrow=True, center=True, device='cuda', seed=0,
    verbose=False,
):
    """
    Frequency-marching rigid registration.

    Searches orientations at the coarsest rung of `schedule`, then refines the
    surviving candidates down the ladder. Each rung localises the solution to
    well inside the next rung's convergence basin, which is what makes the
    final full-resolution refinement converge at all for sharp maps.

    Choosing a schedule: the first rung must be coarse enough that its basin
    exceeds the covering radius of the orientation search, roughly
    1.75 * (6*pi/n_coarse)^(1/3) radians -- about 17 deg at n_coarse=4000.
    30 A satisfies that comfortably for every particle measured. Each
    subsequent rung should be within the previous rung's basin; a factor of
    ~3 in resolution per step is a safe default. The final rung should be
    None (full resolution) whenever the result feeds a quantitative
    comparison such as a map-to-model FSC.

    Parameters
    ----------
    vol_fixed, vol_moving: (D,H,W) arrays
    apix: pixel size in Angstrom
    schedule: low-pass cutoffs in Angstrom, coarse to fine; None = full res
    n_coarse: orientations sampled at the first rung
    top_k: candidates carried out of the search
    narrow: halve the candidate set after each rung (keeping at least one)
    center: initialise the translation from the centre-of-mass difference
    verbose: print the best score at each rung

    Returns
    -------
    dict with keys R, t, score, schedule, n_candidates, history
        R, t are in the convention of apply_rigid_transform, so the result can
        be handed straight to it.
    """
    schedule = list(schedule)
    t_init = None
    if center:
        t_init = density_center_of_mass(vol_fixed) - density_center_of_mass(vol_moving)

    cands, t_used = coarse_orientation_search(
        vol_fixed, vol_moving, apix, resolution=schedule[0], n_samples=n_coarse,
        top_k=top_k, t_init=t_init, device=device, seed=seed,
    )
    if verbose:
        print(f"[multires] search @ {schedule[0]} A: best {cands[0][0]:.4f}, "
              f"t_init={np.round(t_used, 2)}")

    state = [(s, R, np.array(t_used, dtype=float)) for s, R in cands]
    history = []
    for rung in schedule:
        refined = []
        for _, R, t in state:
            Rr, tr, sc = refine_rigid_at_resolution(
                vol_fixed, vol_moving, apix, rung, R, t, device=device)
            refined.append((sc, Rr, tr))
        refined.sort(key=lambda x: x[0])
        history.append({"resolution": rung, "best": refined[0][0],
                        "n": len(refined)})
        if verbose:
            label = "full" if rung is None else f"{rung} A"
            print(f"[multires] refine @ {label}: best {refined[0][0]:.4f} "
                  f"({len(refined)} candidates)")
        state = refined[:max(1, len(refined) // 2)] if narrow else refined

    best = state[0]
    return {"R": best[1], "t": best[2], "score": best[0],
            "schedule": schedule, "n_candidates": top_k, "history": history}


def fourier_resize(vol, factor):
    """
    Sinc-interpolate a cubic volume onto a finer (factor > 1) or coarser
    (factor < 1) grid by zero-padding or cropping in Fourier space.

    Used to take the sting out of spline interpolation: rotating on a 2x
    finer grid and coming back loses less real signal and, more importantly,
    injects far less spurious high-frequency power.
    """
    n = vol.shape[0]
    N = int(round(n * factor))
    F = np.fft.fftshift(np.fft.fftn(vol))
    if N >= n:
        out = np.zeros((N, N, N), dtype=complex)
        o = (N - n) // 2
        out[o:o + n, o:o + n, o:o + n] = F
    else:
        o = (n - N) // 2
        out = F[o:o + N, o:o + N, o:o + N]
    return np.real(np.fft.ifftn(np.fft.ifftshift(out))) * (N / n) ** 3


def apply_rigid_transform(vol, R, t, order=3, inverse=False, upsample=1):
    """
    Apply a rigid transform in a single resampling.

    Composing every stage into one affine and applying it once matters once
    the target is a fraction of a voxel: each separate resampling costs high
    frequency fidelity, and that is exactly what a 3 A map-to-model FSC is
    measuring. order=3 or higher is recommended for quantitative work --
    linear interpolation scores *better* on correlation tests only because it
    smooths both volumes, which is not the same as being more accurate.

    Convention (shared by make_affine_grid and the rest of this module):
        (x_in - c) = R^T @ (x_out - c) - t,  c = shape/2.0, t in ZYX voxels.

    Parameters
    ----------
    vol: (D,H,W) array
    R: (3,3) rotation, ZYX convention
    t: (3,) translation in ZYX voxels
    order: spline order for the interpolation
    inverse: apply the inverse transform instead
    upsample: if > 1, Fourier-interpolate onto a finer grid, rotate there,
        and come back. Recommended for anything quantitative. Measured on the
        GroEL reference at 1.5 A/px, for one rotation, as a fraction of the
        unresampled power:

            shell (frac Nyquist)   order=3   order=5   upsample=2
            0.40 (real signal)       0.854     0.925        0.945
            0.70 (empty)             17.7      5.3          1.7
            0.80 (empty)            51915     17957         3984

        The empty shells matter as much as the signal: a map low-passed at or
        near Nyquist has no power there, so ratios above 1 are interpolation
        artifacts being injected. That injected power is uncorrelated with a
        model and so depresses a map-to-model FSC. Costs factor**3 memory.

    Returns
    -------
    transformed volume
    """
    if upsample and upsample > 1:
        big = fourier_resize(vol, upsample)
        big = apply_rigid_transform(big, R, np.asarray(t) * upsample,
                                    order=order, inverse=inverse, upsample=1)
        return fourier_resize(big, 1.0 / upsample).astype(vol.dtype, copy=False)

    c = np.array(vol.shape) / 2.0
    R = np.asarray(R, dtype=float)
    t = np.asarray(t, dtype=float)
    if inverse:
        matrix, offset = R, c - R @ c + R @ t
    else:
        matrix, offset = R.T, c - R.T @ c - t
    return scipy.ndimage.affine_transform(
        vol, matrix, offset=offset, order=order, mode='constant', cval=0.0)



# ===========================================================================
# Rotation about a known symmetry axis
# ===========================================================================
#
# For a particle with rotational symmetry the roll about the symmetry axis is
# the weakest-determined degree of freedom: all of its signal sits in the
# k = n harmonic of the azimuthal expansion, which is the first thing a
# downsampled or low-passed search destroys. Measured on GroEL, two of six
# refinement runs came out rolled by +-25.7 deg -- almost exactly half of the
# 360/7 = 51.43 deg period, i.e. sitting at the midpoint between two symmetry
# copies where the correlation surface is flattest.
#
# These functions resolve that one angle explicitly, after the axis has been
# aligned. Two details are easy to get wrong and are handled here:
#
#   * Every candidate angle must be interpolated identically.
#     scipy.ndimage.rotate skips resampling at exactly 0 and 360 degrees, so
#     that one point is sharper than its neighbours and scores differently
#     for a purely numerical reason -- a 0.07 ZNCC discontinuity in testing,
#     larger than the signal being chased. The cylindrical correlation below
#     resamples each volume once and then shifts in Fourier space, so all
#     angles are treated alike.
#
#   * An n-fold particle is unchanged by a 360/n roll, so offsets are only
#     meaningful modulo that. Searching a full turn returns n copies of the
#     same answer and lets noise pick among them. If the misalignment is
#     visible by eye it is NOT a symmetry copy and lies inside one asymmetric
#     unit.
# ===========================================================================


def rotate_about_z(vol, deg, order=3, center=None):
    """
    Rotate a (z,y,x) volume about its z axis, via a single affine_transform
    so that every angle -- including zero -- takes the same interpolation
    path. Centre defaults to shape/2.0, matching the rest of this module.
    """
    th = np.radians(deg)
    c_, s_ = np.cos(th), np.sin(th)
    R = np.array([[1.0, 0.0, 0.0], [0.0, c_, -s_], [0.0, s_, c_]])
    c = np.array(vol.shape) / 2.0 if center is None else np.asarray(center, float)
    return scipy.ndimage.affine_transform(
        vol, R.T, offset=c - R.T @ c, order=order, mode='constant', cval=0.0)


def to_cylindrical(vol, nphi=720, rmin=8, rmax=None, order=1, center=None):
    """
    Resample a (z,y,x) volume onto a cylindrical grid (z, r, phi) about the
    z axis. rmin excludes the axis, where every phi samples nearly the same
    voxels and contributes noise rather than signal.

    Returns (cyl, r) where r is used as the cylindrical Jacobian weight.
    """
    D, H, W = vol.shape
    c = np.array(vol.shape) / 2.0 if center is None else np.asarray(center, float)
    cy, cx = c[1], c[2]
    if rmax is None:
        rmax = int(min(cy, cx)) - 2
    r = np.arange(rmin, rmax, 1.0)
    phi = np.arange(nphi) * 2 * np.pi / nphi
    z = np.arange(D)
    Z, Rr, P = np.meshgrid(z, r, phi, indexing='ij')
    out = scipy.ndimage.map_coordinates(
        vol, [Z.ravel(), (cy + Rr * np.sin(P)).ravel(), (cx + Rr * np.cos(P)).ravel()],
        order=order, mode='constant', cval=0.0)
    return out.reshape(len(z), len(r), nphi), r


def azimuthal_correlation_curve(cyl_a, cyl_b, r):
    """
    Correlation between two cylindrical profiles for every roll angle at
    once, via one FFT along phi. Index k corresponds to rolling B by
    k * 360 / nphi degrees. The Jacobian weight r makes this equal the 3D
    volume correlation rather than over-weighting the sparsely sampled axis.
    """
    FA = np.fft.rfft(cyl_a, axis=-1)
    FB = np.fft.rfft(cyl_b, axis=-1)
    w = r[None, :, None]
    cc = np.fft.irfft((w * FA * np.conj(FB)).sum(axis=(0, 1))[None, :],
                      n=cyl_a.shape[-1], axis=-1)[0]
    return np.roll(cc[::-1], 1)


def symmetry_self_correlation(vol, sym_order, order=3, mask=None):
    """
    How well a volume reproduces itself under a 360/sym_order roll about z.

    Both volumes are resampled once so interpolation loss affects them
    equally; comparing an unrotated volume against a rotated one makes even a
    perfectly symmetric map look asymmetric. Values near 0.95+ mean the
    symmetry axis is on z. This is a diagnostic, not a correction: if it is
    low, an azimuth-only model does not apply and the map needs the full
    registration.
    """
    p = 360.0 / sym_order
    a = rotate_about_z(vol, p / 2, order=order)
    b = rotate_about_z(vol, p / 2 + p, order=order)
    if mask is not None:
        a, b = a[mask], b[mask]
    a = (a - a.mean()) / (a.std() + 1e-12)
    b = (b - b.mean()) / (b.std() + 1e-12)
    return float((a * b).mean())


def _fair_zncc_roll(vol_fixed, vol_moving, deg, probe=0.37, order=3, mask=None):
    """ZNCC with both volumes resampled once, so no candidate angle -- and in
    particular not zero -- gets an interpolation advantage."""
    a = rotate_about_z(vol_fixed, probe, order=order)
    b = rotate_about_z(vol_moving, probe + deg, order=order)
    if mask is not None:
        a, b = a[mask], b[mask]
    a = (a - a.mean()) / (a.std() + 1e-12)
    b = (b - b.mean()) / (b.std() + 1e-12)
    return float((a * b).mean())


def refine_roll_about_z(
    vol_fixed, vol_moving, sym_order=None, nphi=720, rmin=8, mask=None,
    min_gain=0.005, validate=True,
):
    """
    Angle by which vol_moving must be rolled about z to best match vol_fixed,
    assuming the symmetry axis is already aligned.

    The FFT peak is only defined modulo the symmetry, so every symmetry copy
    is scored with an interpolation-fair ZNCC and the best is kept. The null
    correction is included among the candidates, so the reported gain can
    never be negative: the worst outcome is "no roll helps", which means the
    residual is not a roll -- check symmetry_self_correlation, and if that is
    high the leftover is translation or an out-of-plane difference.

    Parameters
    ----------
    vol_fixed, vol_moving: (D,H,W) arrays, already aligned on the axis
    sym_order: rotational symmetry order about z (7 for D7); None to search
        the full turn
    mask: optional boolean mask restricting the ZNCC to the molecule
    min_gain: minimum ZNCC gain required to accept a correction
    validate: check the angular sign convention on vol_fixed first and raise
        if it is backwards, rather than silently returning negated angles

    Returns
    -------
    dict with keys angle, gain, zncc_before, zncc_after, curve, accepted
    """
    if validate:
        for truth in (11.0, 29.0):
            rolled = rotate_about_z(vol_fixed, truth, order=3)
            ca, r_ = to_cylindrical(rolled, nphi=nphi, rmin=rmin)
            cb, _ = to_cylindrical(vol_fixed, nphi=nphi, rmin=rmin)
            cc = azimuthal_correlation_curve(ca, cb, r_)
            est = float(np.argmax(cc)) * 360.0 / nphi
            err = (est - truth + 180.0) % 360.0 - 180.0
            if abs(err) > 1.5:
                raise RuntimeError(
                    f"roll sign/convention check failed: applied {truth:+.1f} deg, "
                    f"recovered {est:+.1f} deg (error {err:+.2f}). Refusing to continue.")

    cyl_a, r = to_cylindrical(vol_fixed, nphi=nphi, rmin=rmin)
    cyl_b, _ = to_cylindrical(vol_moving, nphi=nphi, rmin=rmin)
    cc = azimuthal_correlation_curve(cyl_a, cyl_b, r)

    k = int(np.argmax(cc))
    n = len(cc)
    y0, y1, y2 = cc[(k - 1) % n], cc[k], cc[(k + 1) % n]
    den = y0 - 2 * y1 + y2
    kk = k + (0.5 * (y0 - y2) / den if abs(den) > 1e-30 else 0.0)
    angle = kk * 360.0 / nphi

    n_copies = sym_order if sym_order else 1
    cands = [((angle + j * 360.0 / n_copies) + 180.0) % 360.0 - 180.0
             for j in range(n_copies)]
    before = _fair_zncc_roll(vol_fixed, vol_moving, 0.0, mask=mask)
    scored = [(_fair_zncc_roll(vol_fixed, vol_moving, a, mask=mask), a)
              for a in [0.0] + cands]
    after, best = max(scored)

    accepted = (after - before) >= min_gain
    return {"angle": best if accepted else 0.0, "gain": after - before,
            "zncc_before": before, "zncc_after": after, "curve": cc,
            "accepted": accepted}


def compose_rigid(R1, t1, R2, t2):
    """
    Compose two transforms in this module's convention, T1 applied first.

    With T_{R,t}: V'(x) = V(R^T (x - c) - t + c), applying T1 then T2 gives

        R_total = R2 @ R1
        t_total = t1 + R1^T @ t2

    Returned so that a multi-stage alignment can be applied in a single
    resampling instead of one per stage, which matters once the target is a
    fraction of a voxel.
    """
    R1, R2 = np.asarray(R1, float), np.asarray(R2, float)
    t1, t2 = np.asarray(t1, float), np.asarray(t2, float)
    return R2 @ R1, t1 + R1.T @ t2


def align_volume_to_reference(
    vol_moving, vol_reference, apix, schedule=(30.0, 10.0, None),
    n_coarse=4000, top_k=8, sym_order=None, device='cuda', seed=0,
    order=3, return_volume=True, verbose=False,
):
    """
    Full alignment of one map onto a reference: frequency-marching rigid
    registration, an optional roll about the symmetry axis, and a single
    resampling.

    The roll stage is only meaningful for a particle with rotational symmetry
    about z, and only after the rigid stage has put the axis there. It is
    skipped when sym_order is None. symmetry_self_correlation of the
    registered map is reported either way, since a low value means the axis
    is not on z and the roll result should not be trusted.

    Parameters
    ----------
    vol_moving: (D,H,W) map to align
    vol_reference: (D,H,W) reference to align onto
    apix: pixel size in Angstrom
    schedule: low-pass ladder for the rigid stage, coarse to fine
    sym_order: rotational symmetry order about z, e.g. 7 for D7; None to skip
    order: spline order for the single final resampling; 3 or higher for
        quantitative work
    return_volume: also return the aligned map

    Returns
    -------
    dict with R, t, score, roll, sym_self_cc, history, and aligned (if asked).
        R and t are the composed transform; hand them to apply_rigid_transform
        (or to refine_alignment_masked for a second round).
    """
    rigid = register_volumes_multires(
        vol_reference, vol_moving, apix, schedule=schedule, n_coarse=n_coarse,
        top_k=top_k, device=device, seed=seed, verbose=verbose)
    R, t = rigid["R"], rigid["t"]

    registered = apply_rigid_transform(vol_moving, R, t, order=order)
    sym_cc = (symmetry_self_correlation(registered, sym_order)
              if sym_order else float("nan"))

    roll = None
    if sym_order:
        mask = vol_reference > (vol_reference.mean() + vol_reference.std())
        roll = refine_roll_about_z(vol_reference, registered,
                                   sym_order=sym_order, mask=mask)
        if roll["accepted"]:
            R_roll = np.array([[1.0, 0.0, 0.0],
                               [0.0, np.cos(np.radians(roll["angle"])),
                                -np.sin(np.radians(roll["angle"]))],
                               [0.0, np.sin(np.radians(roll["angle"])),
                                np.cos(np.radians(roll["angle"]))]])
            R, t = compose_rigid(R, t, R_roll, np.zeros(3))
        if verbose:
            print(f"[align] roll {roll['angle']:+.2f} deg, gain "
                  f"{roll['gain']:+.4f}, accepted={roll['accepted']}, "
                  f"symZ={sym_cc:.3f}")

    out = {"R": R, "t": t, "score": rigid["score"], "roll": roll,
           "sym_self_cc": sym_cc, "history": rigid["history"]}
    if return_volume:
        out["aligned"] = apply_rigid_transform(vol_moving, R, t, order=order)
    return out


# ===========================================================================
# Second round: local, optionally masked, refinement of the total transform
# ===========================================================================
#
# Round 1 aligns on the whole particle. When part of the particle is
# conformationally heterogeneous (e.g. the 30S head), a whole-particle fit is
# a compromise between rigid bodies; a second round restricted to a mask lets
# the region the downstream metrics use drive the fit.
#
# Three design choices, each made because the alternative was measured to
# give wrong answers:
#
#   * Local only. Round 1 already placed the map, so there is no global
#     search -- one could wander into a basin that scores better on the
#     masked region alone but is a worse answer. A few perturbed restarts
#     check that the starting point is not in a shallow local minimum.
#
#   * The TOTAL transform is refined from the RAW map, not a correction on
#     the round-1 aligned map. The written map is the total transform applied
#     once to the raw map, so this makes the objective and the deliverable
#     the same object (one resampling instead of two). Scoring a correction
#     on an already-resampled map gave "improvements" that came out worse
#     once composed and applied from raw.
#
#   * Every volume is put through a fixed, generic probe transform before
#     scoring. At the identity grid_sample returns the map untouched, while
#     any other transform smooths it, and a smoother map correlates better
#     with a smooth reference -- which biases the optimiser away from the
#     identity by more than the real signal. Probing the reference, the mask
#     and (composed with each candidate) the moving map means all of them are
#     interpolated exactly once for every candidate.
# ===========================================================================

PROBE_EULER = (0.37, -0.23, 0.41)      # degrees, 'xyz'
PROBE_T = (0.31, -0.17, 0.23)          # voxels, ZYX


def probe_transform():
    """The fixed (R, t) applied to every volume before masked scoring."""
    return (Rotation.from_euler('xyz', PROBE_EULER, degrees=True).as_matrix(),
            np.asarray(PROBE_T, float))


def _resample(vol_t, R, t, device):
    """One trilinear grid_sample of a volume under (R, t)."""
    Rm = torch.as_tensor(np.asarray(R, np.float32)[None], device=device)
    tt = torch.as_tensor(np.asarray(t, np.float32)[None], device=device)
    D, H, W = vol_t.shape
    grid = make_affine_grid(Rm, tt, (D, H, W), device)
    return F.grid_sample(vol_t[None, None], grid, mode='bilinear',
                         padding_mode='zeros', align_corners=True)[0, 0]


@torch.no_grad()
def _masked_negcorr(vol_fixed_t, vol_moving_t, mask_t, wsum, euler_xyz, t_zyx, device):
    """
    Negative mask-weighted ZNCC of the moving volume under one candidate.

    vol_fixed_t and mask_t must already be probe-resampled; the candidate is
    composed with the probe so the moving map gets the same single
    interpolation. The mask is applied after resampling, in the reference
    frame, and used as a weight on the statistics rather than multiplied into
    the volumes, so a soft edge does not bias the means.
    """
    R_cand = Rotation.from_euler('xyz', euler_xyz, degrees=True).as_matrix()
    R_probe, t_probe = probe_transform()
    R_c, t_c = compose_rigid(R_cand, np.asarray(t_zyx, float), R_probe, t_probe)
    rot = _resample(vol_moving_t, R_c, t_c, device)
    a, b, w = vol_fixed_t, rot, mask_t
    ma = (a * w).sum() / wsum
    mb = (b * w).sum() / wsum
    sa = torch.sqrt((w * (a - ma) ** 2).sum() / wsum)
    sb = torch.sqrt((w * (b - mb) ** 2).sum() / wsum)
    return float(-((w * (a - ma) * (b - mb)).sum() / wsum / (sa * sb + 1e-30)))


def refine_masked_at_resolution(
    vol_fixed, vol_moving, mask, apix, resolution, x0,
    device='cuda', xtol=1e-4, ftol=1e-7,
):
    """
    Powell refinement of the total transform under a mask, at one rung.

    Parameters
    ----------
    vol_fixed: (D,H,W) reference
    vol_moving: (D,H,W) RAW map (not a previously aligned one)
    mask: (D,H,W) soft 0-1 weight in the reference frame
    apix: pixel size in Angstrom
    resolution: low-pass cutoff in Angstrom; None for full resolution
    x0: (6,) starting parameters, 'xyz' Euler angles in degrees then ZYX
        voxel translation, describing the total transform from the raw map

    Returns
    -------
    x, score: refined parameters and the negative masked ZNCC
    """
    vf = lowpass_volume(vol_fixed, resolution, apix)
    vm = lowpass_volume(vol_moving, resolution, apix)
    R_probe, t_probe = probe_transform()
    ft = _resample(to_tensor(vf, device), R_probe, t_probe, device)
    wt = _resample(to_tensor(mask, device), R_probe, t_probe, device)
    mt = to_tensor(vm, device)
    wsum = wt.sum()
    res = scipy.optimize.minimize(
        lambda p: _masked_negcorr(ft, mt, wt, wsum, p[:3], p[3:], device),
        np.asarray(x0, float), method='Powell',
        options={'xtol': xtol, 'ftol': ftol})
    del ft, mt, wt
    if device != 'cpu':
        torch.cuda.empty_cache()
    return res.x, float(res.fun)


def refine_alignment_masked(
    vol_moving, vol_reference, apix, R_init, t_init, mask=None,
    schedule=(10.0, None), restarts=4, perturb=2.0, device='cuda', seed=0,
):
    """
    Second-round alignment: refine a total transform (R_init, t_init) locally,
    with the correlation computed only inside `mask`.

    Parameters
    ----------
    vol_moving: (D,H,W) RAW map, i.e. the same input given to round 1
    vol_reference: (D,H,W) reference
    apix: pixel size in Angstrom
    R_init, t_init: round-1 transform (e.g. from align_volume_to_reference)
    mask: (D,H,W) soft 0-1 mask in the reference frame. None weights the
        whole box uniformly, which still differs from round 1 through the
        probe debiasing and the restarts, but is mostly a polish.
    schedule: low-pass ladder in Angstrom, coarse to fine; None = full res
    restarts: extra starts perturbed about (R_init, t_init)
    perturb: standard deviation of those perturbations, in degrees (per
        Euler angle) and voxels (per axis)
    seed: random seed for the perturbations

    Returns
    -------
    dict with R, t (total transform from the raw map), score (negative
        masked ZNCC), dRot (deg) and dTrans (voxels) moved from the start
    """
    if mask is None:
        mask = np.ones(vol_reference.shape, dtype=np.float32)
    if mask.shape != vol_reference.shape:
        raise ValueError(f"mask shape {mask.shape} does not match reference "
                         f"shape {vol_reference.shape}")
    R_init = np.asarray(R_init, float)
    t_init = np.asarray(t_init, float)

    x_init = np.concatenate([Rotation.from_matrix(R_init).as_euler('xyz', degrees=True),
                             t_init])
    rng = np.random.default_rng(seed)
    starts = [x_init]
    for _ in range(restarts):
        s = x_init.copy()
        s[:3] += rng.normal(scale=perturb, size=3)
        s[3:] += rng.normal(scale=perturb, size=3)
        starts.append(s)

    best_f, best_x = np.inf, None
    for s in starts:
        x = s
        for rung in schedule:
            x, f = refine_masked_at_resolution(vol_reference, vol_moving, mask,
                                               apix, rung, x, device=device)
        if f < best_f:
            best_f, best_x = f, x

    R = Rotation.from_euler('xyz', best_x[:3], degrees=True).as_matrix()
    t = np.asarray(best_x[3:], float)
    dRot = float(np.degrees(Rotation.from_matrix(R_init.T @ R).magnitude()))
    dTrans = float(np.linalg.norm(t - t_init))
    return {"R": R, "t": t, "score": best_f, "dRot": dRot, "dTrans": dTrans}


# ===========================================================================
# Scoring, symmetry, particles, and transform I/O
# ===========================================================================


def masked_zncc(a, b, mask=None):
    """
    Zero-normalised cross-correlation of two volumes, optionally weighted by
    a mask.

    The statistics are computed inside the mask. Normalising over the whole
    volume and then averaging over the mask is not a correlation and can
    exceed 1, because the mask selects the voxels where both volumes are far
    above their global means.

    Parameters
    ----------
    a, b: (D,H,W) arrays
    mask: None, a boolean mask, or a soft 0-1 weight

    Returns
    -------
    float, correlation in [-1, 1]
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if mask is None:
        w = np.ones_like(a)
    else:
        w = np.asarray(mask, dtype=np.float64)
    s = w.sum()
    ma, mb = (a * w).sum() / s, (b * w).sum() / s
    sa = np.sqrt((w * (a - ma) ** 2).sum() / s)
    sb = np.sqrt((w * (b - mb) ** 2).sum() / s)
    return float((w * (a - ma) * (b - mb)).sum() / s / (sa * sb + 1e-30))


def reference_mask(vol_reference, n_sigma=1.0):
    """Boolean mask of the reference above mean + n_sigma * std."""
    return vol_reference > (vol_reference.mean() + n_sigma * vol_reference.std())


def symmetry_axis_order(sym):
    """
    Order of the principal rotation axis (z, in Relion's convention) for a
    point group, used by the roll refinement of align_volume_to_reference.

    Parameters
    ----------
    sym: point group as named by Relion ('C1', 'C7', 'D7', 'T', 'O', 'I2',
        ...), or None

    Returns
    -------
    int or None: n for Cn / Dn with n > 1; None for C1 / None and for the
        polyhedral groups (T, O, I), whose roll is not refined
    """
    if sym is None:
        return None
    s = str(sym).strip().upper()
    m = re.fullmatch(r'([CD])(\d+)', s)
    if m:
        n = int(m.group(2))
        if n < 1:
            raise ValueError(f"invalid symmetry group '{sym}'")
        return n if n > 1 else None
    if re.fullmatch(r'T|O|I\d?', s):
        return None
    raise ValueError(f"unrecognised symmetry group '{sym}'; expected Cn, Dn, "
                     f"T, O or I[1-4]")


P_FLIP = np.eye(3)[::-1]
ANGLE_COLUMNS = ["rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"]


def volume_to_particle_rotation(R_zyx):
    """
    Convert a volume-space rotation (ZYX index order, as returned by the
    alignment functions) into the matrix that is right-multiplied onto
    particle orientation matrices (sifter.particle.rotation convention):

        R_xyz = P @ R_zyx.T @ P,   P = axis-order flip

    Verified end to end by reconstructing from re-rotated particles. The P
    conjugation and the transpose each flip the sense of the rotation, and
    only their cancellation makes this come out right, so the identity it is
    derived from is asserted rather than trusted.
    """
    R_xyz = P_FLIP @ np.asarray(R_zyx, float).T @ P_FLIP
    assert np.allclose((P_FLIP @ R_xyz @ P_FLIP).T, R_zyx, atol=1e-10), \
        "particle/volume convention identity failed"
    return R_xyz


def rotate_particles(particles, R_zyx):
    """
    Update particle orientations so that a reconstruction from them lands in
    the frame of the aligned map.

    Only the Euler angles are changed, by design: the purpose is to compare
    particle orientation distributions (e.g. preferred orientation) between
    maps in a common frame. The translation part of the map transform has no
    counterpart in the particle coordinates/origins, which are defined
    relative to the tomogram, so they are left untouched.

    Parameters
    ----------
    particles: pandas DataFrame with rlnAngleRot/Tilt/Psi (Relion ZYZ, deg)
    R_zyx: (3,3) volume-space rotation of the map alignment

    Returns
    -------
    a copy of `particles` with updated angles
    """
    from sifter.particle.rotation import euler_to_matrix_batch

    R_xyz = volume_to_particle_rotation(R_zyx)
    out = particles.copy()
    unaligned = euler_to_matrix_batch(out[ANGLE_COLUMNS].values)
    out[ANGLE_COLUMNS] = Rotation.from_matrix(
        unaligned @ R_xyz[None, :, :]).inv().as_euler('ZYZ', degrees=True)
    return out


def save_transform(path, R, t, apix=None, shape=None, **extra):
    """
    Save a rigid transform to an .npz file.

    Keys R_zyx, t_zyx, R_xyz and apix match the files written by the original
    manuscript alignment scripts, so either can be read by load_transform.
    Extra keyword arguments are stored alongside (None values are skipped).
    """
    data = {"R_zyx": np.asarray(R, float), "t_zyx": np.asarray(t, float),
            "R_xyz": volume_to_particle_rotation(R)}
    if apix is not None:
        data["apix"] = float(apix)
    if shape is not None:
        data["shape"] = np.asarray(shape, int)
    data.update({k: v for k, v in extra.items() if v is not None})
    np.savez(path, **data)


def load_transform(path):
    """
    Load a transform written by save_transform.

    Returns
    -------
    dict with R (3,3), t (3,), and apix / shape / source (path of the map the
        transform was determined from) when present, else None
    """
    with np.load(path) as d:
        return {"R": d["R_zyx"], "t": d["t_zyx"],
                "apix": float(d["apix"]) if "apix" in d.files else None,
                "shape": tuple(int(x) for x in d["shape"]) if "shape" in d.files else None,
                "source": str(d["source"]) if "source" in d.files else None}
