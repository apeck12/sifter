
import numpy as np
import torch
import pytest
from sifter.particle.volume import *

def test_taper_mask():
    """" Check the torch/numpy soft masking functions. """
    shape = np.random.randint(5, 14, size=3)
    taper_fraction = np.random.rand()
    tmask = cosine_taper_mask_torch(shape, taper_fraction).cpu().numpy()
    nmask = cosine_taper_mask(shape, taper_fraction)
    assert np.allclose(tmask, nmask)
    assert all(nmask.shape == shape)


def test_pad_volume():
    """ Check the torch/numpy padding functions. """
    dims = np.random.randint(5, 10, size=3)
    volume = np.random.randn(*dims)
    pad_factor = np.random.uniform(1.1, 3)
    tpadded, pdims = pad_volume_torch(torch.from_numpy(volume), pad_factor)
    npadded = pad_volume(volume, pad_factor)
    assert np.allclose(tpadded.cpu().numpy(), npadded)
    assert tuple(np.around(dims * pad_factor).astype(int)) == pdims


def make_gaussian_volume(shape=(64, 64, 64), sigma=6.0, center=None, dtype=np.float32):
    """Create a normalized 3D Gaussian test volume with max intensity 1."""
    D, H, W = shape
    if center is None:
        center = (D / 2, H / 2, W / 2)
    zz, yy, xx = np.meshgrid(
        np.arange(D), np.arange(H), np.arange(W), indexing='ij'
    )
    r2 = (
        (zz - center[0]) ** 2
        + (yy - center[1]) ** 2
        + (xx - center[2]) ** 2
    )
    vol = np.exp(-r2 / (2 * sigma ** 2))
    return vol.astype(dtype)


class TestFourierResample():
    """ Various tests of the Fourier resample functions. """
    @pytest.mark.parametrize("pixel_size_in, pixel_size_out", [(1,1),(2,1.1),(1.1,2.5)])
    def test_numpy_vs_pytorch(self, pixel_size_in, pixel_size_out):
        taper_fraction = np.random.uniform(0, 0.2)
        pad_factor = np.random.uniform(1, 2)
        dims = tuple(np.random.randint(32,48, size=3))
        volume = make_gaussian_volume(dims)

        nvolume = fourier_resample(
            volume, pixel_size_in=pixel_size_in, pixel_size_out=pixel_size_out,
            pad_factor=pad_factor, taper_fraction=taper_fraction,
        )
        tvolume = fourier_resample_torch(
            torch.from_numpy(volume),
            pixel_size_in=pixel_size_in,
            pixel_size_out=pixel_size_out,
            pad_factor=pad_factor, taper_fraction=taper_fraction).cpu().numpy()
        assert np.allclose(nvolume, tvolume, atol=1e-3, rtol=1e-3)

        scale = pixel_size_in / pixel_size_out
        expected_dims = tuple(int(round(d * scale)) for d in dims)
        assert nvolume.shape == expected_dims

    def test_identity_resample_preserves_volume(self):
        """When pixel_size_in == pixel_size_out and no padding/taper, output ~ input."""
        dims = (32, 32, 32)
        volume = make_gaussian_volume(dims)
        result = fourier_resample(
            volume, pixel_size_in=1.0, pixel_size_out=1.0,
            pad_factor=1.0, taper_fraction=0.0,
        )
        assert result.shape == volume.shape
        assert np.allclose(result, volume, atol=1e-3, rtol=1e-3)

    def test_downsample_upsample_roundtrip_approx_recovers_volume(self):
        """Downsampling then upsampling back should approximately recover input
        (allowing for loss of high frequencies)."""
        dims = (32, 32, 32)
        volume = make_gaussian_volume(dims)
        downsampled = fourier_resample(
            volume, pixel_size_in=1.0, pixel_size_out=2.0,
            pad_factor=1.0, taper_fraction=0.0,
        )
        upsampled = fourier_resample(
            downsampled, pixel_size_in=2.0, pixel_size_out=1.0,
            pad_factor=1.0, taper_fraction=0.0,
        )
        assert upsampled.shape == volume.shape
        # Should correlate highly with original despite low-pass filtering
        corr = np.corrcoef(volume.ravel(), upsampled.ravel())[0, 1]
        assert corr > 0.9
