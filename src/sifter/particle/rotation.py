import numpy as np
from scipy.spatial.transform import Rotation
import torch
import torch.nn.functional as F


def rodrigues_rotation(axis: np.ndarray, theta: float) -> np.ndarray:
    """
    Rodrigues' rotation formula to generate a rotation
    matrix based on a rotation of theta about axis.

    Parameters
    ----------
    axis : rotation axis
    theta : rotation angle in radians.

    Returns
    -------
    R : rotation matrix in SO(3).
    """
    axis = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis)
    rotvec = axis / norm * theta
    return Rotation.from_rotvec(rotvec).as_matrix()


def geodesic_distance_SO3_matrix(R1: np.ndarray, R2: np.ndarray, in_degrees: bool=True) -> np.ndarray:
    """
    Geodesic distance on SO(3) between two rotation matrices.
    
    Parameters
    ----------
    R1: first rotation matrix
    R2: second rotation matrix
    in_degrees: if True, return theta in degrees
    
    Returns
    -------
    theta: geodesic distance between two matrices
    """
    R_rel = np.matmul(R2, R1.T)
    cos_theta = (np.trace(R_rel) - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if in_degrees:
        return np.rad2deg(theta)
    return theta


def geodesic_distance_SO3_euler(e1: np.ndarray, e2: np.ndarray, in_degrees: bool=True):
    """
    Geodesic distance on SO(3) between two Euler angles provided
    in intrinsic ZYZ convention and degrees. 
    
    Parameters
    ----------
    e1: first Euler angle
    e2: second Euler angle
    in_degrees: if True, return theta in degrees
    
    Returns
    -------
    geodesic distance between two Euler angles
    """
    R1 = Rotation.from_euler(angles=e1, seq="ZYZ", degrees=True).inv().as_matrix()
    R2 = Rotation.from_euler(angles=e2, seq="ZYZ", degrees=True).inv().as_matrix()
    return geodesic_distance_SO3_matrix(R1, R2, in_degrees=in_degrees)


def euler_to_matrix_batch(eulers: np.ndarray) -> np.ndarray:
    """
    Convert a set of Euler angles in intrinsic ZYZ convention
    and degrees to rotation matrices. 
    
    Parameters
    ----------
    eulers: Euler angles in degrees and intrinsic ZYZ, shape (N, 3) 
    
    Returns
    -------
    rotation matrices of shape (N, 3, 3)
    """
    return Rotation.from_euler('ZYZ', eulers, degrees=True).inv().as_matrix()


def geodesic_distance_SO3_matrix_batch(
    R1, R2, in_degrees: bool=True, return_average: bool = False,
):
    """
    Parallel geodesic distance between rotation matrices on SO(3),
    optionally returning the geodesic average rotation as well.

    Parameters
    ----------
    R1: (..., 3, 3) array of rotation matrices
    R2: (..., 3, 3) array of rotation matrices (broadcastable to R1)
    in_degrees: if True, return theta in degrees
    return_average: if True, also return the geodesic midpoint rotation

    Returns
    -------
    d: (...) array of geodesic distances, in degrees unless in_degrees is False
    avg: (only if return_average) (..., 3, 3) array of midpoint rotation matrices
    """
    R_rel = np.einsum('nji,njk->nik', R1, R2)
    traces = np.trace(R_rel, axis1=1, axis2=2)
    angles = np.arccos(np.clip((traces - 1.0) / 2.0, -1.0, 1.0))
    d = np.degrees(angles) if in_degrees else angles

    if return_average:
        avg = geodesic_midpoint_pairs(R1, R2)
        return d, avg
    return d


def geodesic_distance_symSO3_matrix_batch(
    R1: np.ndarray, R2: np.ndarray, sym_ops: np.ndarray,
    in_degrees: bool=True, return_average: bool=False,
):
    """
    Symmetry-aware geodesic distance between corresponding Euler angles
    from two refinements, minimized over all symmetry equivalents. Optionally
    returns the geodesic average rotation, computed using the symmetry-equivalent 
    of R2 that minimized the distance for each sample.

    Parameters
    ----------
    R1: (..., 3, 3) array of rotation matrices
    R2: (..., 3, 3) array of rotation matrices (broadcastable to R1)
    sym_ops : array (n_sym, 3, 3) rotation matrices
    in_degrees: if True, return theta in degrees
    return_average: if True, also return the geodesic midpoint rotation

    Returns
    -------
    d: (...) array of geodesic distances, in degrees unless in_degrees is False
    avg: (only if return_average) (..., 3, 3) array of midpoint rotation
        matrices, built from the symmetry-equivalent of R2 that minimized
        the distance for each sample
    """
    R1 = np.asarray(R1)
    # materialize any broadcasting up front so the per-sample bookkeeping
    # below always indexes arrays of matching length
    R2 = np.broadcast_to(np.asarray(R2), R1.shape)

    N = R1.shape[0]
    best = np.full(N, np.inf)
    # seed with R2 itself (the identity-operator choice) rather than
    # uninitialized memory, so samples that never win a comparison -- an
    # empty sym_ops, or a NaN making every angle < best False -- fall back
    # to a real rotation instead of garbage
    best_R2_alt = R2.copy() if return_average else None

    for op in sym_ops:            
        R2_alt = R2 @ op # (N,3,3): R2[n] @ op
        angles = geodesic_distance_SO3_matrix_batch(R1, R2_alt, in_degrees=False)
        mask = angles < best
        best = np.where(mask, angles, best)
        if return_average:
            best_R2_alt[mask] = R2_alt[mask]

    d = np.degrees(best) if in_degrees else best

    if return_average:
        avg = geodesic_midpoint_pairs(R1, best_R2_alt)
        return d, avg
    return d


def nearest_symmetry_mate(R_ref: np.ndarray, R: np.ndarray, sym_ops: np.ndarray) -> np.ndarray:
    """
    For each sample, the symmetry-equivalent of R that lies closest to R_ref.

    Parameters
    ----------
    R_ref: (N, 3, 3) reference rotation matrices
    R: (N, 3, 3) rotation matrices to be mapped into R_ref's symmetry copy
    sym_ops: (n_sym, 3, 3) symmetry rotation matrices

    Returns
    -------
    (N, 3, 3) array; entry n is R[n] @ op for whichever op minimizes the
    geodesic distance to R_ref[n]
    """
    R_ref = np.asarray(R_ref)
    R = np.broadcast_to(np.asarray(R), R_ref.shape)
    if sym_ops is None or len(sym_ops) == 0:
        return R.copy()

    best = np.full(len(R_ref), np.inf)
    best_alt = R.copy()
    for op in sym_ops:
        alt = R @ op
        angles = geodesic_distance_SO3_matrix_batch(R_ref, alt, in_degrees=False)
        mask = angles < best
        best = np.where(mask, angles, best)
        best_alt[mask] = alt[mask]
    return best_alt


def chordal_mean_batch(R_stack: np.ndarray) -> np.ndarray:
    """
    Chordal (quaternion L2) mean of K rotations, independently per sample.

    Equivalent to scipy's Rotation.mean() applied to each sample's K
    rotations, but vectorized over samples instead of looping. The mean is
    the dominant eigenvector of sum_k q_k q_k^T, which is sign-invariant and
    so immune to the quaternion double cover.

    Parameters
    ----------
    R_stack: (K, N, 3, 3) array of rotation matrices, K runs x N samples

    Returns
    -------
    (N, 3, 3) array of mean rotation matrices
    """
    K, N = R_stack.shape[0], R_stack.shape[1]
    q = Rotation.from_matrix(R_stack.reshape(-1, 3, 3)).as_quat().reshape(K, N, 4)
    M = np.einsum('kni,knj->nij', q, q)
    # eigh returns ascending eigenvalues, so the dominant vector is last
    vecs = np.linalg.eigh(M)[1][:, :, -1]
    return Rotation.from_quat(vecs).as_matrix()


def karcher_mean_batch(
    R_stack: np.ndarray, max_iter: int = 20, tol: float = 1e-12,
    init: np.ndarray = None,
) -> np.ndarray:
    """
    Karcher (Riemannian / Frechet) mean of K rotations, independently per
    sample: the minimizer of the sum of squared GEODESIC distances.

    Contrast chordal_mean_batch, which minimizes the squared Frobenius
    distance in the embedding and has a closed form. This one has no closed
    form and is found by gradient descent on the manifold,

        M <- M exp( (1/K) sum_k log(M^T R_k) )

    started from the chordal mean. The two coincide exactly at K=2 (both are
    the geodesic midpoint) and to O(theta^3) for tightly clustered inputs;
    they diverge as the spread grows, with the Karcher mean far more
    sensitive to an outlying rotation. See
    refine3d/notes/reliability_from_multiple.txt.

    Uniqueness is only guaranteed when the inputs lie within a geodesic ball
    of radius < pi/2, which widely disagreeing rotations can violate; the
    iteration is capped by max_iter so it always terminates. Outside that
    ball the objective has several local minima and the starting point
    decides which one is reached, so `init` is not a mere speed knob.
    Starting from the chordal mean is better in aggregate but not
    universally: over 8 seeds x 60 uniformly random cases it gave the lower
    total objective every time (by 10-16%) and won or tied on 56-60 of 60
    individual cases, while losing 0-4. Inputs clustered within ~45 deg
    reach the same answer from either start.

    Parameters
    ----------
    R_stack: (K, N, 3, 3) array of rotation matrices, K runs x N samples
    max_iter: maximum number of manifold gradient steps
    tol: convergence threshold on the tangent-space step, in radians
    init: optional (N, 3, 3) starting estimate; defaults to the chordal mean

    Returns
    -------
    (N, 3, 3) array of Karcher mean rotation matrices
    """
    R_stack = np.asarray(R_stack)
    K, N = R_stack.shape[0], R_stack.shape[1]
    M = chordal_mean_batch(R_stack) if init is None else np.array(init, dtype=float)

    for _ in range(max_iter):
        # residuals of each run in the tangent space at M
        rel = np.swapaxes(M, -1, -2)[None] @ R_stack          # (K, N, 3, 3)
        rv = Rotation.from_matrix(rel.reshape(-1, 3, 3)).as_rotvec().reshape(K, N, 3)
        step = rv.mean(axis=0)                                 # (N, 3)
        M = M @ Rotation.from_rotvec(step).as_matrix()
        if np.linalg.norm(step, axis=1).max() < tol:
            break
    return M


def geodesic_distance_SO3_euler_batch(
    e1: np.ndarray, e2: np.ndarray, in_degrees: bool=True, sym_ops: np.ndarray=None,
    return_average: bool = False, average_as_euler: bool = True,
):
    """
    Geodesic distance on SO(3) between two Euler angles provided
    in intrinsic ZYZ convention and degrees. If symmetry ops are
    provided, compute the symmetry-aware geodesic distance.
    
    Parameters
    ----------
    e1: (N, 3) array of Euler angles, or (3,) for a single orientation
    e2: (N, 3) array of Euler angles, or (3,) for a single orientation
    in_degrees: if True, return theta in degrees
    sym_ops : optional (n_sym, 3, 3) array of symmetry rotation matrices
    return_average : if True, also return the average rotation
        (geodesic midpoint), using the symmetry-equivalent of e2 that
        minimizes distance to e1 when sym_ops is provided
    average_as_euler : if True (and return_average), return the average
        rotation as ZYZ Euler angles (degrees) instead of a matrix
    
    Returns
    -------
    d: geodesic distances
    avg : (only if return_average) average rotation, as matrix (N,3,3)
        or Euler angles (N,3) if average_as_euler
    """
    R1 = euler_to_matrix_batch(np.atleast_2d(e1))
    R2 = euler_to_matrix_batch(np.atleast_2d(e2))

    if sym_ops is None:
        result = geodesic_distance_SO3_matrix_batch(
            R1, R2, in_degrees=in_degrees, return_average=return_average
        )
    else:
        result = geodesic_distance_symSO3_matrix_batch(
            R1, R2, sym_ops, in_degrees=in_degrees, return_average=return_average
        )

    if return_average and average_as_euler:
        d, avg_R = result
        avg_euler = Rotation.from_matrix(avg_R).inv().as_euler('ZYZ', degrees=True)
        return d, avg_euler

    return result


def geodesic_midpoint_pairs(R1, R2):
    """
    Geodesic (shortest-path) midpoint for paired rotations.

    Parameters
    ----------
    R1: rotation matrices of shape (N,3,3)
    R2: rotation matrices of shape (N,3,3) 
    
    Returns
    -------
    midpoint rotation matrices of shape (N,3,3)
    """
    # Relative rotation taking R1 -> R2
    rel = Rotation.from_matrix(np.swapaxes(R1, 1, 2) @ R2)

    # Halfway along the geodesic (principal / shortest path)
    half = Rotation.from_rotvec(0.5 * rel.as_rotvec())

    # Midpoint in global frame
    return (Rotation.from_matrix(R1) * half).as_matrix()


def per_rotation_projection(acc, chunk):
    """
    Reduce a chunk of rotated volumes to per-rotation projections along
    the D axis of a (M, D, H, W) tesnor and accumulate across chunks.
 
    Intended as the `reduce_fn` argument to batch_rotate_grid_sample_chunked 
    to generate a projection computed independently for every rotation without 
    materializing the full (M, D, H, W) stack of rotated volumes at once.
  
    Parameters
    ----------
    acc : torch.Tensor of shape (n_so_far, H, W), or None
        The projections accumulated from previous chunks, where
        n_so_far is the number of rotations processed before this
        chunk. None on the first call (i.e. no chunks processed yet).
    
    chunk : torch.Tensor, shape (chunk_size, D, H, W)
        The current chunk's rotated volumes, as produced internally by
        batch_rotate_grid_sample_chunked -- chunk_size rotations, each
        a full (D, H, W) volume.
 
    Returns
    -------
    torch.Tensor, shape (n_so_far + chunk_size, H, W)
        `acc` with this chunk's per-rotation D-axis projections
        appended along the rotation axis. After the final chunk, this
        has shape (M, H, W): one (H, W) projection per rotation.
    """    
    reduced = chunk.sum(axis=1)  # (chunk_size, H, W)
    if acc is None:
        return reduced
    return torch.cat([acc, reduced], dim=0)


def _rotate_chunk(
    volume: torch.tensor, matrices: torch.tensor, mode: str='bilinear',
    padding_mode: str='zeros', voxel_spacing: float=None,
    align_corners: bool=True
) -> torch.Tensor:
    """
    Apply a batch of rotation/affine matrices to one volume via grid_sample.
 
    Parameters
    ----------
    volume : torch.Tensor, shape (D, H, W)
        The input volume. Move to GPU beforehand (volume.cuda()) to run
        there -- everything else follows the input's device/dtype.
    matrices : torch.Tensor, shape (M, 3, 3)
        M rotation (or general linear) matrices, in (D, H, W) axis order,
        mapping OUTPUT center-relative coords -> INPUT center-relative
        coords (rotation is always about the volume center here).
    mode : str
        'bilinear' (trilinear) or 'nearest'.
    padding_mode : str
        'zeros', 'border', or 'reflection'.
    voxel_spacing : tuple of 3 floats, optional
        Physical spacing per axis (dD, dH, dW), only needed for non-cubic
        volumes where you want a geometrically correct rotation rather
        than one distorted by the normalized-cube aspect ratio.
    align_corners : bool
        Passed through to grid_sample; True matches the convention used
        here (corner voxel centers map exactly to -1/+1).
 
    Returns
    -------
    out : torch.Tensor, shape (M, D, H, W)
        One rotated volume per input matrix.
    """
    assert volume.dim() == 3, "volume must be shape (D, H, W)"
    D, H, W = volume.shape
    M = matrices.shape[0]
    device, dtype = volume.device, volume.dtype
    matrices = matrices.to(device=device, dtype=dtype)
 
    # Normalized output coordinate grid in (D, H, W) axis order, each in
    # [-1, 1], 0 at the center (align_corners=True convention).
    d = torch.linspace(-1, 1, D, device=device, dtype=dtype)
    h = torch.linspace(-1, 1, H, device=device, dtype=dtype)
    w = torch.linspace(-1, 1, W, device=device, dtype=dtype)
    gd, gh, gw = torch.meshgrid(d, h, w, indexing='ij')
    grid_dhw = torch.stack([gd, gh, gw], dim=0)  # (3, D, H, W)
 
    if voxel_spacing is not None:
        spacing = torch.tensor(voxel_spacing, device=device, dtype=dtype)
        half_extent = spacing * torch.tensor([D - 1, H - 1, W - 1],
                                              device=device, dtype=dtype) / 2.0
        grid_phys = grid_dhw * half_extent.view(3, 1, 1, 1)
        coords_phys = torch.einsum('mij,jdhw->midhw', matrices, grid_phys)
        coords_dhw = coords_phys / half_extent.view(1, 3, 1, 1, 1)
    else:
        coords_dhw = torch.einsum('mij,jdhw->midhw', matrices, grid_dhw)
        
    # coords_dhw: (M, 3, D, H, W), coordinate axis order (D, H, W)
    # grid_sample wants grid shape (M, D, H, W, 3) with the LAST dim
    # ordered (x, y, z) = (W, H, D) -- reverse of our (D, H, W) order.
    grid = coords_dhw.flip(1).permute(0, 2, 3, 4, 1)
 
    # Reuse the same volume for every matrix via expand (no memory copy).
    vol_batch = volume.view(1, 1, D, H, W).expand(M, 1, D, H, W)
 
    out = F.grid_sample(vol_batch, grid, mode=mode, padding_mode=padding_mode,
                         align_corners=align_corners)  # (M, 1, D, H, W)
    return out[:, 0]  # (M, D, H, W)


def batch_rotate_grid_sample_chunked(
    volume, matrices, mode='bilinear',
    padding_mode='zeros', voxel_spacing=None,
    align_corners=True, chunk_size=8, 
    out_device='cpu', reduce_fn=None,
):
    """
    Memory-bounded batched rotation via grid_sample.
 
    Parameters
    ----------
    volume : torch.Tensor, shape (D, H, W)
        Ideally float32. Put it on the device you want compute to run on
        (e.g. volume.cuda()).
    matrices : torch.Tensor, shape (M, 3, 3)
        Can live on CPU; each chunk gets moved to volume's device.
    mode : str
        'bilinear' (trilinear) or 'nearest'.
    padding_mode : str
        'zeros', 'border', or 'reflection'.
    voxel_spacing : tuple of 3 floats, optional
        Physical spacing per axis (dD, dH, dW), only needed for non-cubic
        volumes where you want a geometrically correct rotation rather
        than one distorted by the normalized-cube aspect ratio.
    align_corners : bool
        Passed through to grid_sample; True matches the convention used
        here (corner voxel centers map exactly to -1/+1).
    chunk_size : int
        Number of matrices processed per grid_sample call. Lower this if
        you're still OOMing; raise it (for more throughput) if you have
        memory to spare. See module docstring for how to pick this.
    out_device : str or torch.device or None
        Where to accumulate results. 'cpu' (default) keeps GPU memory
        free for the next chunk -- important when M is large. Pass None
        or the same device as `volume` to keep everything on-device (only
        do this if you know the full (M, D, H, W) output fits).
        Ignored if `reduce_fn` is given.
    reduce_fn : callable or None
        If given, called as `running = reduce_fn(running, chunk_out)` after
        each chunk (running=None on the first call) instead of storing
        every individual output. Use this whenever you don't actually need
        every rotated volume kept around -- e.g.:
            reduce_fn=lambda acc, x: x.sum(0) if acc is None else acc + x.sum(0)
        for a running sum, or a running max, etc. This is the biggest
        memory win when applicable, since the (M, D, H, W) stack is never
        materialized at all.
 
    Returns
    -------
    If reduce_fn is None: torch.Tensor, shape (M, D, H, W), on out_device.
    If reduce_fn is given: reduce_fn's running accumulator 
    """
    M = matrices.shape[0]
    results = [] if reduce_fn is None else None
    running = None
 
    with torch.no_grad():
        for start in range(0, M, chunk_size):
            mats_chunk = matrices[start:start + chunk_size].to(
                device=volume.device, dtype=volume.dtype)
 
            chunk_out = _rotate_chunk(volume, mats_chunk, mode, padding_mode,
                                       voxel_spacing, align_corners)
 
            if reduce_fn is not None:
                running = reduce_fn(running, chunk_out)
                del chunk_out  # free this chunk's memory before the next iteration
            else:
                dest = chunk_out if out_device is None else chunk_out.to(out_device)
                results.append(dest)
                del chunk_out
 
            if volume.is_cuda:
                torch.cuda.empty_cache()  # return freed memory to the allocator
 
    if reduce_fn is not None:
        return running
    return torch.cat(results, dim=0)


def xyz_matrices_to_zyx(matrices: torch.Tensor) -> torch.Tensor:
    """
    Convert (M, 3, 3) rotation matrices from (X, Y, Z) row/column order
    (RELION/scipy convention) to (Z, Y, X) order, matching MRC volumes
    loaded with (Z, Y, X) axis ordering.

    This is a similarity transform by the reversal permutation P
    (which swaps axis 0 and 2, fixes axis 1): M_zyx = P @ M_xyz @ P.
    Equivalent to reversing both the row and column axes.
    """
    return matrices.flip(dims=(-2, -1))
