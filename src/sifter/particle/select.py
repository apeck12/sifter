import numpy as np
import pandas as pd
from scipy.spatial import KDTree, cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def select_reliable_particles(
    df: pd.DataFrame, 
    ctol: float | tuple | list, 
    rtol: float | tuple | list, 
    below: bool=True,
    eps = 1e-3,
) -> pd.DataFrame:
    """
    Select particles that meet the coordinate and orientation reliability criteria.
    If ctol or rtol is float and below is True, the lower bound is zero.
    If ctol or rtol is float and below is False, the upper bound is the maximum.
    Bounds derived from a float are padded by eps on the selected side, so
    that particles sitting exactly on a threshold -- including the zero-error
    particles that are the most reliable of all -- are retained rather than
    clipped. Bounds supplied directly as a list/tuple are used as given.
    
    Parameters
    ----------
    df: average particle coordinates, with coordinate and orientation discrepancies
    ctol: threshold for inter-run coordinate error
    rtol: threshold for inter-run orientation error
    below: if True, select coordinates below this threshold
        ignored for whichever of ctol/rtol is provided as a list/tuple
    eps: tolerance value so that particles near threshold aren't clipped
    
    Returns
    -------
    df_select: selected particles' original and refined coordinates and discrepancies
    """
    if not isinstance(ctol, (tuple, list)):
        ctol = (-eps, ctol + eps) if below else (ctol, df.cerror.max() + eps)
    if not isinstance(rtol, (tuple, list)):
        rtol = (-eps, rtol + eps) if below else (rtol, df.rerror.max() + eps)
        
    return df[(df.cerror > ctol[0]) & (df.cerror < ctol[1]) & (df.rerror > rtol[0]) & (df.rerror < rtol[1])]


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


def get_run_consensus(points1: np.ndarray, points2: np.ndarray, threshold: float) -> np.ndarray:
    """
    Get consensus coordinates between two input sets, returning 
    the average coordinates for consensus picks. 

    Parameters
    ----------
    points1: first set of coordinates
    points2: second set of coordinates
    threshold: distance threshold to determine matches

    Returns
    -------
    avg_coords: consensus picks with mean coordinates
    """
    tree1 = KDTree(points1)
    tree2 = KDTree(points2)
    raw_matches = tree2.query_ball_tree(tree1, r=threshold)

    avg_coords = []
    for i,m in enumerate(raw_matches):
        if len(m) > 0:
            match2 = points2[i]
            match1 = points1[m]
            if match1.shape[0] == 1:
                match1 = match1[0]
            matches = np.vstack((match1, match2))
            avg_coords.append(np.mean(matches, axis=0))                
    return np.array(avg_coords)


def get_consensus(df1: pd.DataFrame, df2: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """
    Retrieve the consensus picks between two sets of picks across all runs.
    Note that currently the orientation information is dropped.
    
    Parameters
    ----------
    df1: particle set with coordinates as x,y,z columns
    df2: particle set with coordinates as x,y,z columns
    threshold: distance threshold in Angstrom to consider particles a match
    
    Returns
    -------
    df_intersect: overlapping set of particles
    """
    shared_runs = set(df1.run.values) & set(df2.run.values)
    stacked = np.empty((0,3))
    run_list = []

    for run in shared_runs:
        picks1 = df1[df1.run==run][['x','y','z']].values
        picks2 = df2[df2.run==run][['x','y','z']].values
        picks_shared = get_run_consensus(picks1, picks2, threshold=threshold)
        if len(picks_shared) != 0:
            stacked = np.vstack((stacked, picks_shared))
            run_list.extend(len(picks_shared) * [run])

    df_intersect = pd.DataFrame(stacked, columns=['x', 'y', 'z'])
    df_intersect.insert(0, 'run', run_list)
    return df_intersect


def deduplicate_points(points, threshold, return_index=False):
    """
    Remove near-duplicate 3D points using a distance threshold, replacing
    each cluster of points with its centroid prior to deduplication.

    Parameters
    ----------
    points: coordinates array of shape (n, 3)
    threshold: distance below which points are considered duplicates

    Returns
    -------
    unique_points: deduplicated coordinates of shape (m, 3) 
    labels: components label for each input point
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (n, 3)")

    n = len(points)
    if n == 0:
        if return_index:
            return points.copy(), np.array([], dtype=int)
        return points.copy()

    tree = cKDTree(points)
    pairs = tree.query_pairs(r=threshold, output_type="ndarray")

    if len(pairs) == 0:
        if return_index:
            return points.copy(), np.arange(n)
        return points.copy()

    # Build undirected graph of near-duplicate relations
    row = np.concatenate([pairs[:, 0], pairs[:, 1]])
    col = np.concatenate([pairs[:, 1], pairs[:, 0]])
    data = np.ones(len(row), dtype=np.uint8)

    graph = coo_matrix((data, (row, col)), shape=(n, n))
    n_components, labels = connected_components(graph, directed=False)

    counts = np.bincount(labels)
    sums = np.zeros((n_components, 3), dtype=float)
    np.add.at(sums, labels, points)
    unique_points = sums / counts[:, None]
    if return_index:
        return unique_points, labels
    return unique_points
