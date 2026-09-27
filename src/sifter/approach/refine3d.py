import functools
import warnings
import numpy as np
import pandas as pd
import sifter.particle.rotation as rotation
from scipy.spatial.transform import Rotation
from typing import Optional, Dict, List, Sequence, Union


def _align_on_particle_name(dfs: dict, keys: list, align_on: str) -> list:
    """
    Restrict every run to the particles common to all of them, ordered by name.

    Matching is by particle name rather than by row position, so runs whose
    star files list particles in a different order, or which lost particles
    during refinement, still line up. Shared by reliability_from_pairs and
    reliability_from_multiple so the two cannot drift apart.

    Particles missing from any run are dropped, and duplicate names keep only
    their first occurrence; both are reported via warnings rather than passing
    silently, since either usually means something upstream went wrong.

    Parameters
    ----------
    dfs: dict of per-run dataframes
    keys: run keys, in order
    align_on: column holding the particle identifier

    Returns
    -------
    list of dataframes, one per run, of equal length and in the same
    particle order
    """
    missing = [k for k in keys if align_on not in dfs[k].columns]
    if missing:
        raise KeyError(
            f"runs {missing} have no '{align_on}' column to align on; pass "
            f"align_on=None to match particles by row position instead "
            f"(only valid if the frames are already row-aligned)"
        )

    names = {k: dfs[k][align_on].values for k in keys}

    duplicated = {
        k: len(v) - len(np.unique(v)) for k, v in names.items()
    }
    if any(duplicated.values()):
        detail = ", ".join(f"run {k} has {n}" for k, n in duplicated.items() if n)
        warnings.warn(
            f"duplicate '{align_on}' values found ({detail}); only the first "
            f"occurrence of each name is kept",
            UserWarning, stacklevel=3,
        )

    common = functools.reduce(np.intersect1d, [names[k] for k in keys])
    if len(common) == 0:
        raise ValueError(
            f"no particles are shared across all {len(keys)} runs "
            f"(matched on '{align_on}')"
        )

    out = []
    dropped = {}
    for k in keys:
        _, idx, _ = np.intersect1d(names[k], common, return_indices=True)
        out.append(dfs[k].iloc[idx])
        dropped[k] = len(names[k]) - len(idx)

    if any(dropped.values()):
        detail = ", ".join(
            f"run {k} lost {n} of {len(names[k])}" for k, n in dropped.items() if n
        )
        warnings.warn(
            f"aligning on '{align_on}' dropped particles: {detail}; "
            f"{len(common)} particles common to all {len(keys)} runs",
            UserWarning, stacklevel=3,
        )
    return out


def reliability_from_pairs(
    df1: pd.DataFrame, df2: pd.DataFrame, sym_ops: np.ndarray=None,
    align_on: str = 'rlnTomoParticleName',
) -> pd.DataFrame:
    """
    Compute particles' coordinate and orientation discrepancies between two 
    independent refinement runs and gather average positions and orientations.
    
    Parameters
    ----------
    df1: coordinates and euler angles from first refinement run
    df2: coordinates and euler angles from second refinement run
    sym_ops: optional (N,3,3) array of symmetry operations
    align_on: column used to match particles between the two runs. Set to
        None to match by row position instead, which is only valid if the
        frames are already row-aligned.
    
    Returns
    -------
    df: compiled average positions and orientations and their errors
    """
    # map particles between starfiles
    if align_on is not None:
        df1, df2 = _align_on_particle_name({0: df1, 1: df2}, [0, 1], align_on)
        assert all(df1[align_on].values == df2[align_on].values)

    # difference between coordinates and average
    cdelta = np.linalg.norm(df1[['x','y','z']].values - df2[['x','y','z']].values, axis=1)
    cavg = 0.5 * (df1[['x','y','z']].values + df2[['x','y','z']].values)
    
    # difference between euler angles and average
    edelta, eavg = rotation.geodesic_distance_SO3_euler_batch(
        df1[['rot','tilt','psi']].values, df2[['rot','tilt','psi']].values, sym_ops=sym_ops, return_average=True,
    )
    
    # compile together into a pandas dataframe
    compiled = np.hstack((cavg, np.expand_dims(cdelta, axis=0).T, eavg, np.expand_dims(edelta, axis=0).T))
    df = pd.DataFrame(compiled, columns=['x', 'y', 'z', 'cerror', 'rot', 'tilt', 'psi', 'rerror'])
    df.insert(0, 'run', df1.run.values)
    return df


def deprecated_reliability_from_multiple(dfs: dict) -> pd.DataFrame:
    """
    Superseded by reliability_from_multiple; retained for comparison only.

    Symmetry-unaware, and reports the mean distance to the consensus rather
    than the mean pairwise distance. The latter makes its errors exactly half
    those of reliability_from_pairs at K=2, and drifts ~38% between K=2 and
    K=12 for identical data quality (the mean distance to a sample centroid
    is biased by sqrt((K-1)/K)). See notes/reliability_from_multiple.txt.

    Parameters
    ----------
    dfs: dict of dataframes of particles' coordinates and euler angles 
    
    Returns
    -------
    df: compiled average positions and orientations and their errors
    """
    
    # compute coordinate distance between each run and average position per-particle
    cavg = np.mean(np.array([dfs[i][['x','y','z']].values for i in dfs.keys()]), axis=0) 
    cdist = np.array([np.linalg.norm(dfs[i][['x','y','z']].values - cavg, axis=1) for i in dfs.keys()]) 
    cdelta_mean, cdelta_std = np.mean(cdist, axis=0), np.std(cdist, axis=0)

    # compute orientation difference between each run and average orientation per-particle
    Ri = {i: rotation.euler_to_matrix_batch(dfs[i][['rot','tilt','psi']].values) for i in dfs.keys()}
    ravg = np.array([Rotation.from_matrix([Ri[i][entry] for i in Ri.keys()]).mean().as_matrix() for entry in range(len(Ri[list(Ri.keys())[0]]))])
    rdist = np.array([rotation.geodesic_distance_SO3_matrix_batch(Ri[i], ravg) for i in Ri.keys()])
    rdelta_mean, rdelta_std = np.mean(rdist, axis=0), np.std(rdist, axis=0)
    eavg = Rotation.from_matrix(ravg).inv().as_euler('ZYZ',degrees=True)

    # compile together into a pandas dataframe
    compiled = np.hstack((cavg, np.expand_dims(cdelta_mean, axis=0).T, eavg, np.expand_dims(rdelta_mean, axis=0).T))
    df = pd.DataFrame(compiled, columns=['x', 'y', 'z', 'cerror', 'rot', 'tilt', 'psi', 'rerror'])
    df.insert(0, 'run', dfs[list(dfs.keys())[0]].run.values)
    return df


def consensus_rotations_medoid_altmin(
    R_stack: np.ndarray, sym_ops: np.ndarray = None,
    max_iter: int = 10, tol: float = 1e-9, mean_fn=None,
):
    """
    Symmetry-aware consensus orientation by medoid-initialized alternating
    minimization.

    Minimizes sum_k D(Rbar, R_k g_k)^2 jointly over the consensus rotation
    Rbar and the per-run symmetry operators g_k, by alternating

        assign:  g_k  = argmin_g d(Rbar, R_k g)
        update:  Rbar = mean_fn({R_k g_k})

    where D is whichever distance mean_fn minimizes -- chordal by default,
    geodesic if karcher_mean_batch is passed. Either way both steps minimize
    the SAME objective, so it decreases monotonically over a finite
    assignment set and this terminates; 2-3 iterations is typical. The
    assignment step is written with the geodesic distance, but chordal and
    geodesic distance are both strictly increasing functions of the rotation
    angle, so they select the same operator regardless.

    The default consensus is the chordal mean, not the Karcher (geodesic L2)
    mean. At K=2 the two coincide exactly -- both are the normalized
    quaternion sum, i.e. the geodesic midpoint -- so this reduces to
    reliability_from_pairs either way. For K>=3 they differ, by ~4e-4 deg at
    2 deg scatter, ~0.1 deg at 10 deg, and ~7 deg at 45 deg. Only the
    reported consensus orientation is affected: rerror is a pairwise geodesic
    distance over the aligned set and never sees the mean.

    Chordal is the default because it resists being dragged by a single bad
    run, which is the right behaviour when the whole point is to detect
    unreliable particles: with four runs at 2 deg and one outlier at 140 deg,
    the chordal consensus moves 11 deg while the Karcher consensus moves
    28 deg. Use consensus_rotations_medoid_altmin_karcher when matching the
    geodesic metric matters more than outlier resistance.

    Initialized at the medoid -- the run whose total symmetry-aware distance
    to the others is smallest -- rather than at an arbitrary run, so a single
    poorly determined orientation cannot anchor the result. Anchoring on an
    outlier instead costs 3-7%; medoid initialization recovered the global
    optimum (brute force over all |G|^(K-1) assignments) in every case
    tested. See notes/reliability_from_multiple.txt.

    Parameters
    ----------
    R_stack: (K, N, 3, 3) rotation matrices, K runs x N particles
    sym_ops: optional (n_sym, 3, 3) array of symmetry rotation matrices
    max_iter: maximum number of alternating minimization iterations
    tol: convergence threshold on the consensus update, in radians
    mean_fn: callable (K, N, 3, 3) -> (N, 3, 3) averaging the aligned runs;
        defaults to rotation.chordal_mean_batch. Pass
        rotation.karcher_mean_batch for the geodesic L2 mean.

    Returns
    -------
    Rbar: (N, 3, 3) consensus rotation per particle
    aligned: (K, N, 3, 3) each run mapped into the symmetry copy consistent
        with Rbar; a copy of R_stack when sym_ops is None
    """
    R_stack = np.asarray(R_stack)
    K = R_stack.shape[0]
    if mean_fn is None:
        mean_fn = rotation.chordal_mean_batch

    if sym_ops is None or len(sym_ops) == 0:
        return mean_fn(R_stack), R_stack.copy()

    # medoid initialization, per particle
    total = np.zeros(R_stack.shape[:2])
    for i in range(K):
        for j in range(i + 1, K):
            d = rotation.geodesic_distance_symSO3_matrix_batch(
                R_stack[i], R_stack[j], sym_ops, in_degrees=False
            )
            total[i] += d
            total[j] += d
    Rbar = np.take_along_axis(
        R_stack, np.argmin(total, axis=0)[None, :, None, None], axis=0
    )[0]

    aligned = R_stack.copy()
    for _ in range(max_iter):
        for k in range(K):
            aligned[k] = rotation.nearest_symmetry_mate(Rbar, R_stack[k], sym_ops)
        new = mean_fn(aligned)
        shift = rotation.geodesic_distance_SO3_matrix_batch(Rbar, new, in_degrees=False)
        Rbar = new
        if shift.max() < tol:
            break

    for k in range(K):
        aligned[k] = rotation.nearest_symmetry_mate(Rbar, R_stack[k], sym_ops)
    return Rbar, aligned


def consensus_rotations_medoid_altmin_karcher(
    R_stack: np.ndarray, sym_ops: np.ndarray = None, **kwargs,
):
    """
    Karcher-mean variant of consensus_rotations_medoid_altmin.

    Identical in every respect except that the consensus is the Karcher
    (geodesic L2) mean rather than the chordal mean, so the alternating
    minimization minimizes sum_k d_geo(Rbar, R_k g_k)^2 -- the same metric
    every error in this module is reported in. Slower (the mean has no closed
    form) and markedly more sensitive to an outlying run. Pass it through
    reliability_from_multiple's consensus_fn argument:

        reliability_from_multiple(
            dfs, sym_ops=ops,
            consensus_fn=consensus_rotations_medoid_altmin_karcher,
        )

    See consensus_rotations_medoid_altmin for the full description and
    notes/reliability_from_multiple.txt for the comparison.
    """
    return consensus_rotations_medoid_altmin(
        R_stack, sym_ops=sym_ops, mean_fn=rotation.karcher_mean_batch, **kwargs
    )


def reliability_from_multiple(
    dfs: dict, sym_ops: np.ndarray = None,
    consensus_fn=consensus_rotations_medoid_altmin,
    align_on: str = 'rlnTomoParticleName',
) -> pd.DataFrame:
    """
    Compute particles' coordinate and orientation discrepancies across an
    arbitrary number of refinement runs, with optional symmetry handling.

    Errors are reported as the MEAN PAIRWISE distance between runs, not as
    the mean distance to the consensus. Two reasons: it is independent of the
    number of runs (distance-to-consensus drifts ~38% between K=2 and K=12
    for identical data quality), and at K=2 it reduces exactly to
    reliability_from_pairs, so ctol/rtol transfer between both functions and
    across all K. Note this is 2x the scale of
    deprecated_reliability_from_multiple. See notes/reliability_from_multiple.txt.

    Orientation pairs are compared after being mapped into a single, globally
    consistent set of symmetry copies by consensus_fn -- not by letting each
    pair pick its own symmetry mate independently.

    Parameters
    ----------
    dfs: dict of dataframes of particles' coordinates and euler angles
    sym_ops: optional (n_sym, 3, 3) array of symmetry rotation matrices
    consensus_fn: callable (R_stack, sym_ops=...) -> (Rbar, aligned), used to
        resolve the symmetry copies; swap in an alternative strategy here
    align_on: column used to match particles across runs, the same way
        reliability_from_pairs does. Set to None to match by row position
        instead, which is only valid if the frames are already row-aligned.

    Returns
    -------
    df: compiled average positions and orientations and their errors
    """
    keys = list(dfs.keys())
    K = len(keys)
    if K < 2:
        raise ValueError(f"need at least 2 runs to measure a discrepancy, got {K}")

    frames = (_align_on_particle_name(dfs, keys, align_on)
              if align_on is not None else [dfs[k] for k in keys])

    coords = np.array([f[['x', 'y', 'z']].values for f in frames])  # (K, N, 3)
    cavg = coords.mean(axis=0)

    R_stack = np.array([
        rotation.euler_to_matrix_batch(f[['rot', 'tilt', 'psi']].values)
        for f in frames
    ])
    Rbar, aligned = consensus_fn(R_stack, sym_ops=sym_ops)
    eavg = Rotation.from_matrix(Rbar).inv().as_euler('ZYZ', degrees=True)

    pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
    cerror = np.mean(
        [np.linalg.norm(coords[i] - coords[j], axis=1) for i, j in pairs], axis=0
    )
    rerror = np.mean(
        [rotation.geodesic_distance_SO3_matrix_batch(aligned[i], aligned[j])
         for i, j in pairs], axis=0
    )

    compiled = np.hstack((cavg, cerror[:, None], eavg, rerror[:, None]))
    df = pd.DataFrame(
        compiled, columns=['x', 'y', 'z', 'cerror', 'rot', 'tilt', 'psi', 'rerror']
    )
    df.insert(0, 'run', frames[0].run.values)
    return df


def process_replicates(
    refine_stars: List[str], xdim: int, ydim: int, zdim: int, pixel_size: float, diameter: float,
    sym: str = None,
) -> pd.DataFrame:
    """
    Process replicate runs from 3D template-based refinement:
    1. compute the per-particle discrepancy metrics, and
    2. omit particles too near tomogram boundaries.

    Parameters
    ----------
    refine_stars: list
        list of final data starfiles from replicate refinement runs
    xdim: int
        x dimensions of the tilt-series
    ydim: int
        y dimensions of the tilt-series
    zdim: int
        number of depth pixels tomograms were reconstructed with
    pixel_size: float
        pixel size of tilt-series in Angstrom
    diameter: float
        particles within this distance to the tomogram edge will be removed
    sym: str, optional
        point group as named by Relion, e.g. 'C2', 'D7', 'T', 'O', 'I2'. If
        given, orientation discrepancies are minimized over that group's
        symmetry operators, so that runs landing in different symmetry copies
        of the same physical orientation are not counted as disagreeing.
        Leave as None for C1.

    Returns
    -------
    picks: pd.DataFrame,
        compiled average positions and orientations and their errors
    """
    from sifter.dataio.relion import convert_from_relion5
    from sifter.particle.select import omit_edge_particles
    from sifter.particle.symmetry import sym_ops_from_group

    sym_ops = sym_ops_from_group(sym) if sym is not None else None
    global_shifts = np.array([xdim * pixel_size, ydim * pixel_size, zdim * pixel_size])
    dfs = {i:convert_from_relion5(rs, global_shifts=global_shifts) for i,rs in enumerate(refine_stars)}
    picks = reliability_from_multiple(dfs, sym_ops=sym_ops)
    picks = omit_edge_particles(picks, diameter, xdim, ydim, zdim, pixel_size)
    return picks
