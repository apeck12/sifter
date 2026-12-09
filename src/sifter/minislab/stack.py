import warnings
import numpy as np
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from copick.impl.filesystem import CopickRootFSSpec
from sifter.minislab.subvolume import render_even, get_subvolume


def process_run(root, run_name, extract_shape, coords_pixels, tomo_type, angpix_tomo,
                 stack, row_indices):
    """
    Generate 2D projections for all particles picked in a single run,
    writing each result directly into the shared `stack` array.

    Intended to be called as a task submitted to a ThreadPoolExecutor, where
    `root` is a single CopickRootFSSpec instance shared across all threads
    and `stack` is a preallocated array shared across all tasks. Because
    each run writes only to its own disjoint set of rows (given by
    `row_indices`), concurrent in-place writes from different threads are
    safe without additional locking.

    Parameters
    ----------
    root : CopickRootFSSpec
        Shared copick root instance, created once in the main thread and
        reused by every task to avoid re-instantiating it per run.
    run_name : str
        Name of the copick run to process.
    extract_shape : tuple of int
        Shape (in voxels) of the subvolume to extract around each particle,
        as (depth, height, width) or similar, matching `get_subvolume`'s
        expected shape convention.
    coords_pixels : np.ndarray
        Array of shape (n_particles_in_run, 3) giving the xyz particle
        coordinates in tomogram pixel/voxel units (i.e. already divided by
        `angpix_tomo`).
    tomo_type : str
        Tomogram type to fetch from the run (e.g. "denoised", "wbp").
    angpix_tomo : float
        Voxel spacing (angstroms/pixel) of the tomogram to fetch.
    stack : np.ndarray
        Preallocated array of shape (n_particles, extract_shape[0],
        extract_shape[1]) shared across all tasks; this function writes
        this run's projections into it in place.
    row_indices : np.ndarray
        Array of shape (n_particles_in_run,) giving the row indices into
        `stack` (and the original picks table) corresponding to each entry
        in `coords_pixels`, in the same order.

    Returns
    -------
    run_name : str
        The same run name passed in, returned so progress/completion can be
        tracked by the caller (e.g. via `as_completed`).
    """    
    run = root.get_run(run_name)
    volume = run.get_voxel_spacing(angpix_tomo).get_tomograms(tomo_type=tomo_type)[0].numpy()

    for i, cpix in enumerate(coords_pixels):
        stack[row_indices[i]] = np.sum(get_subvolume(cpix, volume, extract_shape), axis=0)

    return run_name


def generate(picks, config, extract_shape, tomo_type, angpix_tomo, n_workers=8):
    """
    Generate a stack of per-particle 2D projections in parallel across runs,
    using a thread pool (all threads share one copick root instance).

    Parameters
    ----------
    picks : pandas.DataFrame
        Table of particle picks with at least columns 'run', 'x', 'y', 'z',
        where xyz coordinates are in physical units (e.g. angstroms)
        consistent with `angpix_tomo`.
    config : str
        Path to the copick project configuration file.
    extract_shape : tuple of float
        Desired extraction shape in physical units (e.g. angstroms); will be
        converted to an even number of tomogram voxels internally.
    tomo_type : str
        Tomogram type to fetch from each run (e.g. "denoised", "wbp").
    angpix_tomo : float
        Voxel spacing (angstroms/pixel) of the tomogram used for extraction.
    n_workers : int, optional
        Number of worker processes in the pool. Default is 8.

    Returns
    -------
    stack : np.ndarray
        Array of shape (n_particles, extract_shape[0], extract_shape[1])
        containing one 2D projection per particle, in the same row order as
        the input `picks` DataFrame.
    """
    extract_shape = render_even((np.array(extract_shape) / angpix_tomo).astype(int))

    _, idx = np.unique(picks.run.values, return_index=True)
    run_names = picks.run.values[np.sort(idx)]

    n_particles = len(picks)
    stack = np.zeros((n_particles, extract_shape[0], extract_shape[1]), dtype=np.float32)

    run_indices = {
        run_name: np.where(picks.run.values == run_name)[0]
        for run_name in run_names
    }

    # Built once, shared by every thread — no per-worker re-instantiation needed.
    root = CopickRootFSSpec.from_file(config)

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = {
            ex.submit(
                process_run,
                root,
                run_name,
                extract_shape,
                picks.loc[picks.run == run_name, ['x', 'y', 'z']].values / angpix_tomo,
                tomo_type,
                angpix_tomo,
                stack,
                run_indices[run_name],
            ): run_name
            for run_name in run_names
        }
        for f in tqdm(as_completed(futures), total=len(futures)):
            f.result()

    return stack


def normalize(
    particles: np.ndarray,
    radius: float = 0.9,
    subtract_ramp: bool = False,
    rel_std_floor: float = 1e-5,
) -> np.ndarray:
    """
    Normalize each particle RELION-style, so that its background
    has zero mean and unit standard deviation.

    The background is every pixel outside a circle centered on the
    image. For each particle, the mean and standard deviation of
    those pixels are computed, then the mean is subtracted from all
    pixels and the result is divided by the standard deviation. This
    follows relion_preprocess --norm (normalise() in RELION's
    src/image.cpp).

    Parameters
    ----------
    particles: np.ndarray, shape (n_particles, ny, nx)
        particle stack with a float dtype; modified in place
    radius: float
        radius of the excluded central circle, as a fraction of half
        the box size. Pixels at r >= radius * (box / 2) form the
        background. RELION's GUI default (a background diameter of
        75% of the box) corresponds to radius=0.75.
    subtract_ramp: bool
        if True, fit a plane a*x + b*y + c to each particle's background
        by least squares and subtract it from the whole particle before
        computing the background statistics. This matches RELION's
        default; False matches relion_preprocess --no_ramp.
    rel_std_floor: float
        a particle is treated as flat if its background standard
        deviation is at or below rel_std_floor times its dynamic range
        (max - min of the input particle, before any ramp subtraction).
        Flat particles are left unnormalized (after any ramp
        subtraction) and listed in a warning, as RELION does, instead of
        dividing by ~0. Because the floor is relative, it does not
        depend on the data's units, and the default of 1e-5 sits above
        float32 rounding residue (~1e-7 relative).

    Returns
    -------
    particles: np.ndarray
        the input array, normalized in place
    """
    pshape = particles[0].shape
    y, x = np.indices(pshape)
    center = pshape[1] / 2 - 0.5, pshape[0] / 2 - 0.5
    r = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
    background = r >= np.min(center) * radius
    if not background.any():
        raise ValueError(f"radius={radius} leaves no background pixels in a {pshape} box")

    dynamic_range = particles.max(axis=(1, 2)) - particles.min(axis=(1, 2))

    if subtract_ramp:
        # least-squares plane a*x + b*y + c fit to each particle's background,
        # solved for all particles at once; coordinates are centered for conditioning
        xc, yc = x - center[0], y - center[1]
        design = np.stack([xc[background], yc[background], np.ones(background.sum())], axis=1)
        coeffs, *_ = np.linalg.lstsq(design, particles[:, background].T, rcond=None)
        a, b, c = (coeffs[i][:, np.newaxis, np.newaxis] for i in range(3))
        particles -= (a * xc + b * yc + c).astype(particles.dtype)

    bg_pixels = particles[:, background]
    mu_background = bg_pixels.mean(axis=1)
    sigma_background = bg_pixels.std(axis=1)

    # <= so that constant particles (std = range = 0) are caught
    flat = sigma_background <= rel_std_floor * dynamic_range
    if flat.any():
        warnings.warn(
            f"{flat.sum()} particle(s) have background std <= {rel_std_floor} x their "
            f"dynamic range and were not normalized: {np.flatnonzero(flat).tolist()}"
        )
    ok = ~flat
    particles[ok] -= mu_background[ok, np.newaxis, np.newaxis]
    particles[ok] /= sigma_background[ok, np.newaxis, np.newaxis]
    return particles
