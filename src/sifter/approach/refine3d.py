import numpy as np
import pandas as pd
import sifter.particle.rotation as rotation
from scipy.spatial.transform import Rotation
from typing import Optional, Dict, List, Sequence, Union


def reliability_from_pairs(df1: pd.DataFrame, df2: pd.DataFrame) -> pd.DataFrame:
    """
    Compute particles' coordinate and orientation discrepancies between two 
    independent refinement runs and gather average positions and orientations.
    
    Parameters
    ----------
    df1: coordinates and euler angles from first refinement run
    df2: coordinates and euler angles from second refinement run
    
    Returns
    -------
    df: compiled average positions and orientations and their errors
    """
    # map particles between starfiles
    _, idx1, idx2 = np.intersect1d(df1.rlnTomoParticleName.values, df2.rlnTomoParticleName.values, return_indices=True)
    df1, df2 = df1.iloc[idx1], df2.iloc[idx2]
    assert all(df1.rlnTomoParticleName.values == df2.rlnTomoParticleName.values)

    # difference between coordinates and average
    cdelta = np.linalg.norm(df1[['x','y','z']].values - df2[['x','y','z']].values, axis=1)
    cavg = 0.5 * (df1[['x','y','z']].values + df2[['x','y','z']].values)
    
    # difference between euler angles and average
    edelta = rotation.geodesic_distance_SO3_euler_batch(df1[['rot','tilt','psi']].values, df2[['rot','tilt','psi']].values)
    R1 = rotation.euler_to_matrix_batch(df1[['rot','tilt','psi']].values)
    R2 = rotation.euler_to_matrix_batch(df2[['rot','tilt','psi']].values)
    Ravg = rotation.geodesic_midpoint_pairs(R1, R2)
    eavg = Rotation.from_matrix(Ravg).inv().as_euler("ZYZ", degrees=True)
    
    # compile together into a pandas dataframe
    compiled = np.hstack((cavg, np.expand_dims(cdelta, axis=0).T, eavg, np.expand_dims(edelta, axis=0).T))
    df = pd.DataFrame(compiled, columns=['x', 'y', 'z', 'cerror', 'rot', 'tilt', 'psi', 'rerror'])
    df.insert(0, 'run', df1.run.values)
    return df


def reliability_from_multiple(dfs: dict) -> pd.DataFrame:
    """
    Compute particles' coordinate and orientation discrepancies between each
    run and their average positions/rotations and gather errors and averages.
    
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
    rdist = np.array([rotation.geodesic_distance_so3_matrix_batch(Ri[i], ravg) for i in Ri.keys()])
    rdelta_mean, rdelta_std = np.mean(rdist, axis=0), np.std(rdist, axis=0)
    eavg = Rotation.from_matrix(ravg).inv().as_euler('ZYZ',degrees=True)

    # compile together into a pandas dataframe
    compiled = np.hstack((cavg, np.expand_dims(cdelta_mean, axis=0).T, eavg, np.expand_dims(rdelta_mean, axis=0).T))
    df = pd.DataFrame(compiled, columns=['x', 'y', 'z', 'cerror', 'rot', 'tilt', 'psi', 'rerror'])
    df.insert(0, 'run', dfs[list(dfs.keys())[0]].run.values)
    return df


def process_replicates(
    refine_stars: List[str], xdim: int, ydim: int, zdim: int, pixel_size: float, diameter: float,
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
        
    Returns
    -------
    picks: pd.DataFrame,
        compiled average positions and orientations and their errors
    """
    from sifter.dataio.relion import convert_from_relion5
    from sifter.particle.select import omit_edge_particles

    global_shifts = np.array([xdim * pixel_size, ydim * pixel_size, zdim * pixel_size])
    dfs = {i:convert_from_relion5(rs, global_shifts=global_shifts) for i,rs in enumerate(refine_stars)}
    picks = reliability_from_multiple(dfs)
    picks = omit_edge_particles(picks, diameter, xdim, ydim, zdim, pixel_size)
    return picks
