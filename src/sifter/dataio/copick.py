import numpy as np
import pandas as pd
import copick
from copick.ops.get import get_picks
from scipy.spatial.transform import Rotation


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
            rot = np.array(cset.transformation_)[:3,:3] # Ignore Translation Vector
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
