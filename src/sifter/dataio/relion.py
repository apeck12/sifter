import os
import starfile
import numpy as np
import pandas as pd
from sifter.dataio.mrc import (
    load_mrc,
    get_voxel_size,
    get_dimensions,
)


def convert_from_relion5(
    fname: str, 
    global_shifts:np.array=np.array([0,0,0]), 
    apply_refined_shifts:bool=True, 
    include_max_prob:bool=False,
    include_nsig_samples:bool=False,
    include_particle_name:bool=True,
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
    include_particle_name: if True, retain rlnTomoParticleName column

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
    if include_particle_name:
        df_convert['rlnTomoParticleName'] = df_input['rlnTomoParticleName']
    
    return df_convert


def make_stack_starfile(
    in_stack: str,
    out_star: str,
    angpix_tiltseries: float,
    ctf_corrected: bool = True,
    eulers: np.ndarray = None,
) -> None:
    """
    Generate a Relion starfile for the input particle stack.

    Parameters
    ----------
    in_stack: input particle stack in .mrcs format
    out_star: output star file
    angpix_tiltseries: tilt-series pixel size
    ctf_corrected: CTF has already been corrected
    eulers: array of Euler angles in Relion-convention
    """
    fname = os.path.basename(in_stack)
    angpix_tomo = get_voxel_size(in_stack)
    n_particles, extract_dim, extract_dim_y = get_dimensions(in_stack)
    assert extract_dim == extract_dim_y

    grp_optics = {
        'rlnVoltage': [300.0],
        'rlnSphericalAberration': [2.7],
        'rlnAmplitudeContrast': [0.1],
        'rlnTomoTiltSeriesPixelSize': [angpix_tiltseries],
        'rlnOpticsGroup': [1],
        'rlnOpticsGroupName': ['optics1'],
        'rlnCtfDataAreCtfPremultiplied': [1 if ctf_corrected else 0],
        'rlnImageDimensionality': [2],
        'rlnImagePixelSize': [angpix_tomo],
        'rlnImageSize': [extract_dim],
    }

    grp_particles = {
        'rlnImageName': [f"{num}@{fname}" for num in range(n_particles)],
        'rlnOpticsGroup': n_particles * [1],
        'rlnGroupNumber': n_particles * [1],
    }
    if eulers is not None:
        for i,key in enumerate(['rlnAngleRot', 'rlnAngleTilt', 'rlnAnglePsi']):
            grp_particles[key] = eulers[:,i]

    dstack = {'optics': pd.DataFrame.from_dict(grp_optics), 'particles': pd.DataFrame.from_dict(grp_particles)}
    starfile.write(dstack, out_star)
