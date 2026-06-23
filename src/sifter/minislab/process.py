import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from copick.impl.filesystem import CopickRootFSSpec
from sifter.minislab.subvolume import render_even
from sifter.minislab.minislab import Minislab
from sifter.dataio.mrc import save_mrc
from sifter.dataio.relion import make_stack_starfile


def normalize_stack(particles: np.ndarray, radius: float = 0.9) -> np.ndarray:
    """
    Normalize a stack on a per-particle basis. The central
    region inside the supplied fractional radius is masked
    to compute the per-particle mean and standard deviation.

    Parameters
    ----------
    particles: stack of particles
    radius: boundary for computing standard deviation

    Returns
    -------
    particles: normalized particle stack
    """
    pshape = particles[0].shape
    y, x = np.indices(pshape)
    center = pshape[1] / 2 - 0.5, pshape[0] / 2 - 0.5
    r = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
    mask = np.broadcast_to(r < np.min(center) * radius, particles.shape).astype(int)
    particles_masked = np.ma.masked_array(particles, mask=mask)

    mu_background = np.mean(particles_masked, axis=(1,2)).data
    sigma_background = np.std(particles_masked, axis=(1,2)).data
    particles -= mu_background[:,np.newaxis,np.newaxis]
    particles /= sigma_background[:,np.newaxis,np.newaxis]
    return particles


def generate_stack(picks: pd.DataFrame, config: str, output: str, extract_shape: tuple, tomo_type: str,
                   angpix_tomo: float, angpix_tiltseries: float, oriented: bool=True)-> None:
    """
    Generate a particle stack as input for Relion's 2D classification
    from the given picks. The stack contains per-particle projections
    where the projection axis is the Z axis of the tomogram.
    
    Parameters
    ----------
    picks: particle's coordinates and orientations
    config: copick configuration file
    output: path to output starfile and stack file (.mrcs)
    extract_shape: X,Y,Z extraction shape in Angstrom
    tomo_type: copick tomogram type 
    angpix_tomo: tomogram voxel size in Angstrom
    angpix_tiltseries: tilt series pixel size in Angstrom
    oriented: write picks' orientations to particle starfile
    """
    root = CopickRootFSSpec.from_file(config)
    extract_shape = (np.array(extract_shape)/angpix_tomo).astype(int)
    extract_shape = render_even(extract_shape)

    montage = Minislab(extract_shape, [0])
    _, idx = np.unique(picks.run.values, return_index=True)
    for run_name in tqdm(picks.run.values[np.sort(idx)]):
        run = root.get_run(run_name)
        volume = run.get_voxel_spacing(angpix_tomo).get_tomograms(tomo_type=tomo_type)[0].numpy()
        coords = picks[picks.run==run_name][['x','y','z']].values
        coords_pixels = coords / angpix_tomo
        montage.make_minislabs(coords_pixels, volume, run_name, config)
    stack = montage.make_stack(output, angpix_tomo)

    stack = normalize_stack(stack)
    save_mrc(os.path.join(output, "particles_relion.mrcs"), -1*stack, apix=angpix_tomo)
    make_stack_starfile(
        os.path.join(output, "particles_relion.mrcs"),
        os.path.join(output, "particles_relion.star"),
        angpix_tiltseries=angpix_tiltseries,
        eulers=picks[['rot','tilt','psi']].values if oriented else None,
    )
