import os
from pathlib import Path
import starfile
import numpy as np
import pandas as pd
from sifter.dataio.relion import (
    convert_from_relion5,
    make_stack_starfile,
)
from sifter.dataio.mrc import (
    save_mrc, load_mrc, get_voxel_size, get_dimensions,
)


def test_convert_from_relion5():
    """" Test that correct values are pulled from an example Relion-5 file."""
    test_dir = Path(__file__).parent
    fn = os.path.join(test_dir, "example.star")
    global_shifts = np.array([4096 * 1.54, 4096 * 1.54, 1200 * 1.54])
    test = convert_from_relion5(fn, global_shifts=global_shifts)

    ref = starfile.read(fn)['particles']
    assert np.allclose(test.x, ref.rlnCenteredCoordinateXAngst.values - ref.rlnOriginXAngst.values + global_shifts[0]/2)
    assert np.allclose(test.y, ref.rlnCenteredCoordinateYAngst.values - ref.rlnOriginYAngst.values + global_shifts[1]/2)
    assert np.allclose(test.z, ref.rlnCenteredCoordinateZAngst.values - ref.rlnOriginZAngst.values + global_shifts[2]/2)
    assert np.allclose(test.rot, ref.rlnAngleRot)
    assert np.allclose(test.tilt, ref.rlnAngleTilt)
    assert np.allclose(test.psi, ref.rlnAnglePsi)

@pytest.mark.skip(reason="Function was replaced, need to update test")
def test_make_stack_starfile():
    """ Verify that mock particles starfile matches reference. """
    test_dir = Path(__file__).parent
    fn = os.path.join(test_dir, "example_particles.star")
    ref = starfile.read(fn)
    
    image_dim = ref['optics'].rlnImageSize.values[0]
    angpix_tiltseries = ref['optics'].rlnTomoTiltSeriesPixelSize.values[0]
    angpix_tomo = ref['optics'].rlnImagePixelSize.values[0]
    
    save_mrc("particles_relion.mrcs", np.random.randn(len(ref['particles']), image_dim, image_dim), apix=angpix_tomo)
    make_stack_starfile("particles_relion.mrcs", "test.star", angpix_tiltseries, 
                        eulers=ref['particles'][['rlnAngleRot','rlnAngleTilt','rlnAnglePsi']].values)
    
    test = starfile.read("test.star")
    pd.testing.assert_frame_equal(test['optics'], ref['optics'])
    pd.testing.assert_frame_equal(test['particles'], ref['particles'])
    
    os.remove("test.star")
    os.remove("particles_relion.mrcs")
    

def test_mrc_functions():
    """
    Test mrc functions: loading, retrieving voxel size and saving.
    """
    apix = 5
    out_name = "test.mrc"

    vol = np.random.randn(5, 3, 3).astype(np.float32)
    save_mrc(out_name, vol, apix=apix)
    assert get_voxel_size(out_name) == apix
    assert get_dimensions(out_name) == vol.shape

    same_vol = load_mrc(out_name)
    np.testing.assert_array_equal(vol, same_vol)
    os.remove(out_name)


