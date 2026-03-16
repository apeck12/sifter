import starfile
import numpy as np
import pandas as pd


def convert_from_relion5(
    fname: str, 
    global_shifts:np.array=np.array([0,0,0]), 
    apply_refined_shifts:bool=True, 
    include_max_prob:bool=False,
    include_nsig_samples:bool=False,
)-> pd.DataFrame:
    """
    Convert coordinates from Relion5 to copick conventions, pulling
    orientation information and optionally the max prob values.

    Parameters
    ----------
    fname: particles starfile 
    global_shifts: global shifts to apply to convert to copick coordinate conventions
    apply_refined_shifts: whether to apply Relion's refined shifts
    include_max_prob: if True, retain rlnMaxValueProbDistribution column
    include_nsig_samples: if True, retain rlnNrOfSignificantSamples column

    Returns
    -------
    df_convert: converted coordinates and orientation information
    """
    df_input = starfile.read(fname)['particles']
    
    df_convert = df_input[['rlnTomoName', 'rlnAngleRot', 'rlnAngleTilt', 'rlnAnglePsi']].copy()
    df_convert.rename(columns={
        "rlnTomoName": "run",
        "rlnAngleRot": "rot",
        "rlnAngleTilt": "tilt",
        "rlnAnglePsi": "psi",
    }, inplace=True)
    
    for i,axis in enumerate(['x','y','z']):
        coords = df_input[f'rlnCenteredCoordinate{axis.upper()}Angst'] 
        if apply_refined_shifts:
            coords -= df_input[f'rlnOrigin{axis.upper()}Angst']
        coords += global_shifts[i] / 2
        df_convert.insert(loc=i+1, column=axis, value=coords)

    if include_max_prob:
        df_convert['rlnMaxValueProbDistribution'] = df_input['rlnMaxValueProbDistribution']
    if include_nsig_samples:
        df_convert['rlnNrOfSignificantSamples'] = df_input['rlnNrOfSignificantSamples']
    df_convert['rlnTomoParticleName'] = df_input['rlnTomoParticleName']
    
    return df_convert
