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


def normalize(particles: np.ndarray, radius: float = 0.9) -> np.ndarray:
    """
    Normalize a stack on a per-particle basis. The central
    region inside the supplied fractional radius is masked
    to compute the per-particle mean and standard deviation.

    Parameters
    ----------
    particles: np.ndarray
        particle stack
    radius: float 
        boundary for computing standard deviation

    Returns
    -------
    particles: np.ndarray
        normalized particle stack
    """
    pshape = particles[0].shape
    y, x = np.indices(pshape)
    center = pshape[1] / 2 - 0.5, pshape[0] / 2 - 0.5
    r = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
    mask = np.broadcast_to(r < np.min(center) * radius, particles.shape).astype(int)
    particles_masked = np.ma.masked_array(particles, mask=mask)

    mu_background = np.mean(particles_masked, axis=(1,2)).data
    sigma_background = np.std(particles_masked, axis=(1,2)).data
    particles -= mu_background[:,np.newaxis,np.newaxis]
    particles /= sigma_background[:,np.newaxis,np.newaxis]
    return particles
