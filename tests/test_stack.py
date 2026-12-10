import numpy as np
import pytest

from sifter.minislab.stack import normalize

N_PART = 6
BOX = 32


def _background(box=BOX, radius=0.9):
    """Boolean background mask with the same geometry normalize() uses."""
    y, x = np.indices((box, box))
    c = box / 2 - 0.5
    return np.hypot(x - c, y - c) >= c * radius


def _stack(seed=0, n=N_PART, box=BOX):
    """Noise with per-particle offset/scale plus a bright central disc."""
    rng = np.random.default_rng(seed)
    offsets = rng.uniform(-5, 5, size=(n, 1, 1))
    scales = rng.uniform(0.5, 3, size=(n, 1, 1))
    stack = offsets + scales * rng.standard_normal((n, box, box))
    stack[:, ~_background(box, 0.5)] += 50.0  # "particle" well inside the circle
    return stack.astype(np.float32)


def _ramps(n=N_PART, box=BOX, seed=1):
    """Per-particle planes a*x + b*y + c in absolute pixel coordinates."""
    rng = np.random.default_rng(seed)
    y, x = np.indices((box, box))
    a, b, c = (rng.uniform(-1, 1, size=(n, 1, 1)) for _ in range(3))
    return (a * x + b * y + 10 * c).astype(np.float32)


def _reference(particles, radius=0.9, subtract_ramp=False):
    """Independent per-particle loop implementation of RELION's normalise()."""
    out = particles.astype(np.float64).copy()
    bg = _background(out.shape[-1], radius)
    y, x = np.indices(out.shape[1:])
    for img in out:
        if subtract_ramp:
            A = np.stack([x[bg], y[bg], np.ones(bg.sum())], axis=1)
            (pa, pb, pc), *_ = np.linalg.lstsq(A, img[bg], rcond=None)
            img -= pa * x + pb * y + pc
        img -= img[bg].mean()
        img /= img[bg].std()
    return out


def test_background_has_zero_mean_unit_std():
    out = normalize(_stack())
    bg = out[:, _background()]
    np.testing.assert_allclose(bg.mean(axis=1), 0, atol=1e-5)
    np.testing.assert_allclose(bg.std(axis=1), 1, atol=1e-5)


def test_central_signal_does_not_affect_statistics():
    stack = _stack()
    brighter = stack.copy()
    brighter[:, ~_background()] += 1000.0  # only touches excluded pixels
    out, out_bright = normalize(stack), normalize(brighter)
    bg = _background()
    np.testing.assert_allclose(out[:, bg], out_bright[:, bg], atol=1e-5)


@pytest.mark.parametrize("radius", [0.5, 0.75, 0.9])
def test_matches_reference_without_ramp(radius):
    stack = _stack()
    np.testing.assert_allclose(
        normalize(stack.copy(), radius=radius), _reference(stack, radius), atol=1e-4)


@pytest.mark.parametrize("radius", [0.5, 0.75, 0.9])
def test_matches_reference_with_ramp(radius):
    stack = _stack() + _ramps()
    np.testing.assert_allclose(
        normalize(stack.copy(), radius=radius, subtract_ramp=True),
        _reference(stack, radius, subtract_ramp=True), atol=1e-4)


def test_ramp_is_removed_when_requested():
    noise = _stack()
    with_ramp = noise + _ramps()
    # the plane is fit and removed, so the result matches the ramp-free stack
    np.testing.assert_allclose(
        normalize(with_ramp.copy(), subtract_ramp=True),
        normalize(noise.copy(), subtract_ramp=True), atol=1e-3)


def test_ramp_not_subtracted_by_default():
    stack = _stack() + 5 * _ramps()
    default = normalize(stack.copy())
    np.testing.assert_allclose(default, _reference(stack), atol=1e-4)
    assert not np.allclose(default, normalize(stack.copy(), subtract_ramp=True), atol=1e-2)


def test_zero_std_particle_is_skipped_with_warning():
    stack = _stack()
    stack[2] = 7.0  # flat image
    expected_others = _reference(np.delete(stack, 2, axis=0))
    with pytest.warns(UserWarning, match=r"\[2\]"):
        out = normalize(stack)
    assert np.all(np.isfinite(out))
    np.testing.assert_array_equal(out[2], 7.0)
    np.testing.assert_allclose(np.delete(out, 2, axis=0), expected_others, atol=1e-4)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_flat_after_ramp_subtraction_is_skipped(dtype):
    # a pure plane has nonzero raw std but ~zero std once the ramp is removed;
    # in float32 the fit leaves ~1e-7 rounding residue, which the relative floor catches
    stack = _ramps()[:1].astype(dtype)
    with pytest.warns(UserWarning):
        out = normalize(stack, subtract_ramp=True)
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, 0, atol=1e-4)


@pytest.mark.parametrize("units", [1e-12, 1.0, 1e6])
def test_floor_is_independent_of_units(units, recwarn):
    stack = _stack().astype(np.float64)
    expected = _reference(stack)
    out = normalize(stack * units)
    assert not any(issubclass(w.category, UserWarning) for w in recwarn)
    np.testing.assert_allclose(out, expected, atol=1e-4)


def test_low_snr_background_is_still_normalized(recwarn):
    # background std is 1e-3 of the dynamic range: well above the 1e-5 floor
    rng = np.random.default_rng(3)
    stack = 1e-3 * rng.standard_normal((2, BOX, BOX))
    stack[:, ~_background(BOX, 0.5)] += 10.0
    expected = _reference(stack)
    out = normalize(stack)
    assert not any(issubclass(w.category, UserWarning) for w in recwarn)
    np.testing.assert_allclose(out, expected, atol=1e-6)


def test_no_background_pixels_raises():
    with pytest.raises(ValueError, match="no background"):
        normalize(_stack(), radius=2.0)


def test_in_place_and_dtype_preserved():
    stack = _stack()
    out = normalize(stack, subtract_ramp=True)
    assert out is stack
    assert out.dtype == np.float32
