import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
import copick
from copick.ops.get import get_picks
from copick.models import CopickLocation, CopickPoint


def convert_copick_entry(
    root: copick.models.CopickRoot,
    user_id: str,
    session_id: str,
    particles: list,
    run_names: list=[],
) -> pd.DataFrame:
    """
    Convert copick-formatted coordinates to DataFrame format.
    
    Parameters
    ----------
    root: CopickRoot object
    user_id: user ID
    session_id: session ID
    particles: list of particles
    run_names: list of select run names

    Returns
    -------
    dataframe of annotations
    """
    if len(run_names)==0:
        run_names = [r.name for r in root.runs]
    picks = get_picks(root, run_names, user_id, session_id, particles, parallel=True)
    
    entry = []    
    for pickset in picks:
        particle, run_name = pickset.pickable_object_name, pickset.run.name
        for cset in pickset.points:
            rot = np.array(cset.transformation_)[:3,:3] 
            r = Rotation.from_matrix(rot)
            eulers = r.inv().as_euler('ZYZ',degrees=True)

            entry.append({
                'run': run_name, 
                'particle_type': particle,
                'x': cset.location.x, 
                'y': cset.location.y, 
                'z': cset.location.z,
                'rot': eulers[0],
                'tilt': eulers[1],
                'psi': eulers[2],
            })

    return pd.DataFrame(entry)


def coords_to_copick(
    root: copick.models.CopickRoot,
    picks: pd.DataFrame,
    particle: str,
    user_id: str,
    session_id: str,
):
    """
    Convert a set of coordinates to copick format. Input coordinates
    should be provided as a DataFrame with the following columns: run
    for the tomogram name; x, y, and z for the particles' positions; 
    and rot, tilt, and psi for the Euler angles (ZYZ intrinsic, deg.).

    Parameters
    ----------
    root: copick.impl.filesystem.CopickRootFSSpec object
    picks: picks associated with run name and x,y,z columns
    particle: particle name
    user_id: copick user id
    session_id: copick session id
    """
    order = "xyz"
    MATRIX_TRANSFORM = {"xyz": lambda x: x, "zyx": np.flip}
    matrix_transform = MATRIX_TRANSFORM[order]

    run_names = np.unique(picks.run.values)
    for run_name in run_names:
        pts = []
        run_coords = picks[picks.run==run_name][['x','y','z','rot','psi','tilt']].values
        for c in run_coords:
            rmatrix = np.eye(4)
            rmatrix[:3,:3] = matrix_transform(Rotation.from_euler(angles=c[3:], seq="ZYZ", degrees=True).inv().as_matrix())
            pts.append(CopickPoint(location=CopickLocation(x=c[0], y=c[1], z=c[2]), transformation_=rmatrix.tolist()))
            
        run = root.get_run(run_name)
        if run is None:
            run = root.new_run(run_name)

        new_picks = run.new_picks(
            object_name=particle,
            session_id=session_id,
            user_id=user_id,
        )
        new_picks.points = pts
        new_picks.store()
