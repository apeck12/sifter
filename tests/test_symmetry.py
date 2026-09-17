import re
import glob
import pytest
import numpy as np
from scipy.spatial.transform import Rotation
from importlib.resources import files
from sifter.particle.symmetry import (
    generate_sym_ops,
    random_orientations_asymmetric_unit,
    reduce_to_asymmetric_unit,
)


def _discover_sym_groups():
    sym_files = list(files("sifter.particle.data").glob("expand_*.star"))
    groups = {}
    for f in sym_files:
        match = re.search(r"expand_([A-Za-z]+\d+)\.star", f.name)
        if match:
            groups[match.group(1)] = f
    return groups


SYM_FILES = _discover_sym_groups()
N_ORIENT = 500


@pytest.fixture(scope="session")
def sym_ops_cache():
    """Compute sym_ops once per test session, keyed by sym group."""
    return {sym: generate_sym_ops(str(f)) for sym, f in SYM_FILES.items()}


@pytest.fixture(scope="session")
def random_eulers_cache(sym_ops_cache):
    """Compute random orientations once per test session, keyed by sym group."""
    return {
        sym: random_orientations_asymmetric_unit(
            N_ORIENT, sym=sym, sym_ops=ops, seed=42
        )
        for sym, ops in sym_ops_cache.items()
    }


@pytest.fixture(params=sorted(SYM_FILES.keys()))
def sym_group(request):
    """Parametrized fixture -- any test that requests this runs once per group."""
    return request.param


def check_domain_membership(euler_batch, sym, sym_ops=None, tol=1e-4):
    """
    Verify that every orientation in euler_batch (n,3) satisfies the
    asymmetric-unit constraints for the given symmetry.
    """
    if sym[0] in ("C", "D"):
        n = int(sym[1:])
        rot = euler_batch[:, 0]
        tilt = euler_batch[:, 1]
        period = 360.0 / n

        rot_ok = np.all((rot >= -tol) & (rot < period + tol))
        if sym[0] == "D":
            tilt_ok = np.all(tilt <= 90 + tol)
            assert rot_ok and tilt_ok, "D-symmetry domain violated"
        else:
            assert rot_ok, "C-symmetry domain violated"

    elif sym[0] == "I":
        assert sym_ops is not None, "sym_ops required to check In domain membership"
        for e in euler_batch:
            R = Rotation.from_euler('ZYZ', e, degrees=True).inv().as_matrix()
            orbit = np.array([
                Rotation.from_matrix(R @ op).inv().as_euler('ZYZ', degrees=True)
                for op in sym_ops
            ])
            tilt = orbit[:, 1]
            rot_mod = orbit[:, 0] % 360.0
            own_tilt, own_rot = e[1], e[0] % 360.0

            better = (tilt < own_tilt - tol) | (
                (np.abs(tilt - own_tilt) <= tol) & (rot_mod < own_rot - tol)
            )
            assert not np.any(better), f"I-symmetry domain violated for {e}"
    else:
        raise NotImplementedError
    
    
def check_idempotency(euler_batch, sym_ops, sym, atol=1e-4):
    """
    Verify that reduced orientations map to themselves.
    """
    for e in euler_batch:
        e2 = reduce_to_asymmetric_unit(e, sym_ops, sym)
        assert np.allclose(e, e2, atol=atol), (e, e2)

        
def check_uniformity(euler_batch, sym, sym_ops=None, n_ref=20000, seed=123):
    """
    Confirm that samples are uniformly distributed within the domain. 
    """
    from scipy.stats import kstest, ks_2samp

    if sym[0] in ("C", "D"):
        n = int(sym[1:])
        period = 360.0 / n
        rot = euler_batch[:, 0]
        ks_rot = kstest(rot / period, 'uniform') # rot should be uniform on [0, period)

        if sym[0] == "D":
            cos_tilt = np.cos(np.radians(euler_batch[:, 1]))
            ks_tilt = kstest(cos_tilt, 'uniform')
            return ks_rot, ks_tilt
        return ks_rot, None

    elif sym[0] == "I":
        assert sym_ops is not None, "sym_ops required for I uniformity check"
        rng = np.random.default_rng(seed)
        ref = Rotation.random(n_ref, random_state=rng)
        ref_eulers = np.array([
            reduce_to_asymmetric_unit(
                r.inv().as_euler('ZYZ', degrees=True), sym_ops, sym
            )
            for r in ref
        ])
        ks_rot = ks_2samp(euler_batch[:, 0], ref_eulers[:, 0])
        ks_tilt = ks_2samp(euler_batch[:, 1], ref_eulers[:, 1])
        return ks_rot, ks_tilt

    raise NotImplementedError


def check_orbit_consistency(sym_ops, sym, n_test=2000, seed=0):
    """
    Check that the full set of symmetry-equivalents maps to the same orientation.
    """
    rng = np.random.default_rng(seed)
    expected_order = len(sym_ops)  # should be 2n for Dn, n for Cn
    test_rots = Rotation.random(n_test, random_state=rng)

    for R in test_rots.as_matrix():
        # generate the full orbit of this orientation
        orbit_eulers = np.array([
            Rotation.from_matrix(R @ op).inv().as_euler('ZYZ', degrees=True)
            for op in sym_ops
        ])
        reduced = np.array([
            reduce_to_asymmetric_unit(e, sym_ops, sym) for e in orbit_eulers
        ])
        # all members of the orbit must reduce to (numerically) the same answer
        assert np.allclose(reduced, reduced[0], atol=1e-3), \
            f"Orbit inconsistency for {sym}"
    print(f"{sym}: orbit size={expected_order}, consistency OK")

    
def compare_domain_widths(sym_ops_D2, sym_ops_D7, n_samples=20000, seed=0):
    """
    Specifically compare D2 and D7, confirming that angular width in rot
    scales as 1/n while the tilt restriction is identical.
    """
    eulers_D2 = random_orientations_asymmetric_unit(
        n_samples, "D2", sym_ops=sym_ops_D2, seed=seed)
    eulers_D7 = random_orientations_asymmetric_unit(
        n_samples, "D7", sym_ops=sym_ops_D7, seed=seed)

    rot_range_D2 = eulers_D2[:, 0].max() - eulers_D2[:, 0].min()
    rot_range_D7 = eulers_D7[:, 0].max() - eulers_D7[:, 0].min()

    ratio = rot_range_D2 / rot_range_D7
    print(f"rot range D2={rot_range_D2:.2f}, D7={rot_range_D7:.2f}, ratio={ratio:.2f}")

    # expected ratio = 7/2 = 3.5
    assert np.isclose(ratio, 3.5, atol=0.2)

    # tilt restriction should be essentially identical (both Dn)
    assert eulers_D2[:, 1].max() <= 90 + 1e-3
    assert eulers_D7[:, 1].max() <= 90 + 1e-3


class TestSymmetryFunctions:

    def test_domain_membership(self, sym_group, random_eulers_cache, sym_ops_cache):
        check_domain_membership(random_eulers_cache[sym_group], sym_group, sym_ops=sym_ops_cache[sym_group])

    def test_idempotency(self, sym_group, sym_ops_cache, random_eulers_cache):
        check_idempotency(
            random_eulers_cache[sym_group], sym_ops_cache[sym_group], sym_group
        )

    def test_orbit_consistency(self, sym_group, sym_ops_cache):
        check_orbit_consistency(sym_ops_cache[sym_group], sym_group)

    def test_uniformity(self, sym_group, random_eulers_cache, sym_ops_cache):
        ks_rot, ks_tilt = check_uniformity(
            random_eulers_cache[sym_group], sym_group, sym_ops=sym_ops_cache[sym_group],
        )
        assert ks_rot.pvalue > 0.01, f"{sym_group}: rot angle not uniform"
        if ks_tilt is not None:
            assert ks_tilt.pvalue > 0.01, f"{sym_group}: tilt angle not uniform"

    def test_expected_sym_op_counts(self, sym_group, sym_ops_cache):
        if sym_group[0] == "I":
            expected_order = 60  # I1-I4 are just axis-orientation conventions
        elif sym_group[0] == "D":
            n = int(sym_group[1:])
            expected_order = 2 * n 
        elif sym_group[0] == "C":
            n = int(sym_group[1:])
            expected_order = n
        else:
            raise NotImplementedError("Only I, D, and C symmetries are currently supported")
        assert len(sym_ops_cache[sym_group]) == expected_order


class TestD2D7Comparison:

    @pytest.fixture(autouse=True)
    def _require_D2_and_D7(self, sym_ops_cache):
        if "D2" not in sym_ops_cache or "D7" not in sym_ops_cache:
            pytest.skip("Requires both D2 and D7 symmetry expansion files")

    def test_D7_more_restricted_than_D2(self, random_eulers_cache):
        eulers_D2 = random_eulers_cache["D2"]
        eulers_D7 = random_eulers_cache["D7"]

        rot_range_D2 = eulers_D2[:, 0].max() - eulers_D2[:, 0].min()
        rot_range_D7 = eulers_D7[:, 0].max() - eulers_D7[:, 0].min()
        ratio = rot_range_D2 / rot_range_D7

        assert ratio == pytest.approx(3.5, abs=0.3)
        assert eulers_D2[:, 1].max() <= 90 + 1e-3
        assert eulers_D7[:, 1].max() <= 90 + 1e-3
