import numpy as np
import pandas as pd


def select_reliable_particles(
    df: pd.DataFrame, 
    ctol: float, 
    rtol: float, 
    below: bool=True,
    symmetry: float=-1,
) -> pd.DataFrame:
    """
    Select particles that meet the coordinate and orientation reliability criteria.
    
    Parameters
    ----------
    df: average particle coordinates, with coordinate and orientation discrepancies
    ctol: threshold for inter-run coordinate error
    rtol: threshold for inter-run orientation error
    max_distance: maximum distance to map refined to original coordinates
    below: if True, select coordinates below this threshold
    symmetry: multiples of this value are considered rotationally equivalent
    
    Returns
    -------
    df_select: selected particles' original and refined coordinates and discrepancies
    """
    if symmetry == -1:
        wrap_rerror = np.min(np.vstack((df.rerror.values, 180 - df.rerror.values)).T, axis=1)
    else:
        wrap_rerror = np.min(np.vstack((df.rerror.values % symmetry, (180 - df.rerror.values) % symmetry)).T, axis=1)
        
    if below:
        df_select = df[(df.cerror < ctol) & (wrap_rerror < rtol)]
    else:
        df_select = df[(df.cerror > ctol) & (wrap_rerror > rtol)]
    
    return df_select


def omit_edge_particles(
    df: pd.DataFrame, 
    diameter: float, 
    x: int, y: int, z: int, 
    pixel_size: float,
) -> pd.DataFrame:
    """
    Remove particles within the particle's diameter from one
    of the tomogram edges.
    
    Parameters
    ----------
    df: particles, with coordinates as x,y,z columns
    diameter: particle diameter
    x: X dimension of tomogram
    y: Y dimension of tomogram
    z: Z dimension of tomogram
    pixel_size: pixel size in Angstrom

    Returns
    -------
    select particles not within specified distance of tomogram edge
    """
    x_edge = np.min(np.vstack((df.x.values, x * pixel_size - df.x.values)).T, axis=1)
    y_edge = np.min(np.vstack((df.y.values, y * pixel_size - df.y.values)).T, axis=1)
    z_edge = np.min(np.vstack((df.z.values, z * pixel_size - df.z.values)).T, axis=1)
    return df[(x_edge > diameter) & (y_edge > diameter) & (z_edge > diameter)]
