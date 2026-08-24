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


def make_particles_starfile(
    fname: str,
    stack_shape: tuple,
    voxel_spacing: float,
    ctf_precomputed: bool=True,
) -> None:
    """
    Generate a particles starfile corresponding to the particles mrcs file,
    following Relion's 1-indexing convention.
    
    Parameters
    ----------
    fname: str
        path to corresponding particles mrcs file
    stack_shape: tuple
        stack dimensions (n_particles, xdim, ydim)
    voxel_spacing: float
        stack pixel size in Angstrom
    ctf_precomputed: bool, default True
        whether stack is CTF-premultiplied
    """
    
    assert stack_shape[1] == stack_shape[2], "Extraction shape must be same in x and y"
    
    grp_optics = pd.DataFrame.from_dict([{
        'rlnVoltage': 300.0,
        'rlnSphericalAberration': 2.7,
        'rlnAmplitudeContrast': 0.1,
        'rlnOpticsGroup': 1,
        'rlnOpticsGroupName': 'optics1',
        'rlnCtfDataAreCtfPremultiplied': 1 if ctf_precomputed else 0,
        'rlnImageDimensionality': 2,
        'rlnImagePixelSize': voxel_spacing,
        'rlnImageSize': stack_shape[1],
    }])

    prefix = os.path.basename(fname)
    grp_particles = pd.DataFrame.from_dict({
        'rlnImageName': [f"{num+1}@{prefix}" for num in range(stack_shape[0])],
        'rlnOpticsGroup': stack_shape[0] * [1],
        'rlnGroupNumber': stack_shape[0] * [1],
    })
    
    out_star = fname.replace(".mrcs", ".star")
    stack_manager = {'optics': grp_optics, 'particles': grp_particles}
    starfile.write(stack_manager, out_star)
    print(f"Wrote particles starfile to {out_star}")
