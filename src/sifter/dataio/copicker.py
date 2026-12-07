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
    overwrite: bool = False,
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
    overwrite: if True, replace existing picks for this particle, user_id
        and session_id; otherwise copick raises if any already exist
    """
    order = "xyz"
    MATRIX_TRANSFORM = {"xyz": lambda x: x, "zyx": np.flip}
    matrix_transform = MATRIX_TRANSFORM[order]

    run_names = np.unique(picks.run.values)
    for run_name in run_names:
        pts = []
        run_coords = picks[picks.run==run_name][['x','y','z','rot','tilt','psi']].values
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
            exist_ok=overwrite,
        )
        new_picks.points = pts
        new_picks.store()


def match_run_names(
    run_names,
    copick_run_names,
    strip_prefix: str = None,
) -> tuple:
    """
    Map run (tomogram) names, e.g. from a Relion starfile, onto the run names
    of a copick project, optionally removing a prefix first. Names that do not
    start with the prefix are left unchanged.

    Parameters
    ----------
    run_names: iterable of run names to map
    copick_run_names: iterable of run names present in the copick project
    strip_prefix: prefix to remove from each run name, e.g. a session name

    Returns
    -------
    mapping: dict from each input run name to its copick run name
    unmatched: sorted list of input run names with no copick counterpart
    """
    available = set(copick_run_names)
    mapping, unmatched = {}, []
    for name in sorted(set(run_names)):
        mapped = name.removeprefix(strip_prefix) if strip_prefix else name
        mapping[name] = mapped
        if mapped not in available:
            unmatched.append(name)
    return mapping, unmatched


def suggest_run_prefix(run_names, copick_run_names) -> str | None:
    """
    Infer a common prefix whose removal maps every run name onto a copick run
    name, e.g. '25oct20a_' for '25oct20a_Position_1' -> 'Position_1'.

    For each name the longest copick run name it ends with is taken as the
    match, so 'Position_10_1' is not mistaken for a suffix of 'Position_1'.
    Names with no copick counterpart under any prefix (e.g. tomograms absent
    from the project) are ignored.

    Returns
    -------
    the prefix if all matchable names agree on a single one, else None
    """
    available = sorted(set(copick_run_names), key=len, reverse=True)
    prefixes = set()
    for name in set(run_names):
        match = next((c for c in available if name.endswith(c) and len(name) > len(c)), None)
        if match is not None:
            prefixes.add(name[:-len(match)])
    return prefixes.pop() if len(prefixes) == 1 else None


def find_existing_picks(
    root: copick.models.CopickRoot,
    particle: str,
    user_id: str,
    session_id: str,
) -> list:
    """
    Names of the runs that already hold picks for this particle, user_id and
    session_id. Names should already be in copick's sanitized form.
    """
    return [run.name for run in root.runs
            if run.get_picks(object_name=particle, user_id=user_id, session_id=session_id)]


def map_runs_to_copick(
    picks: pd.DataFrame,
    copick_run_names,
    strip_prefix: str = None,
    infer_prefix: bool = True,
) -> tuple:
    """
    Rename the run column of a picks table to copick run names, and drop
    particles in runs that the copick project does not contain.

    Parameters
    ----------
    picks: DataFrame with a run column, e.g. from process_replicates
    copick_run_names: run names present in the copick project
    strip_prefix: prefix to remove from the run names; if None and some names
        do not match, a common prefix is inferred when infer_prefix is True
    infer_prefix: whether to infer a prefix when strip_prefix is None

    Returns
    -------
    picks: copy with copick run names, rows in unmatched runs removed, and
        the index reset
    info: dict with the prefix used (or None), the unmatched input run names,
        and n_dropped, the number of particles removed
    """
    mapping, unmatched = match_run_names(picks.run.values, copick_run_names, strip_prefix)
    if unmatched and strip_prefix is None and infer_prefix:
        hint = suggest_run_prefix(unmatched, copick_run_names)
        if hint is not None:
            strip_prefix = hint
            mapping, unmatched = match_run_names(picks.run.values, copick_run_names, strip_prefix)
    keep = ~picks.run.isin(unmatched)
    out = picks[keep].copy()
    out["run"] = out["run"].map(mapping)
    info = {"prefix": strip_prefix, "unmatched": unmatched, "n_dropped": int((~keep).sum())}
    return out.reset_index(drop=True), info
