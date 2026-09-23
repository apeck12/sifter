import re
import numpy as np
import pytest
from importlib.resources import files
from scipy.spatial.transform import Rotation as R
from sifter.particle.rotation import (
    geodesic_distance_SO3_matrix,
    geodesic_distance_SO3_euler,
    rodrigues_rotation,
    geodesic_distance_SO3_euler_batch,
    geodesic_distance_SO3_matrix_batch,
    geodesic_distance_symSO3_matrix_batch,
    geodesic_midpoint_pairs,
)
from sifter.particle.symmetry import SYM_OP_PRECISION_DEG, generate_sym_ops


def _discover_sym_groups():
    sym_files = list(files("sifter.particle.data").glob("expand_*.star"))
    groups = {}
    for f in sym_files:
        match = re.search(r"expand_([A-Za-z]+\d*)\.star", f.name)
        if match:
            groups[match.group(1)] = f
    return groups


SYM_FILES = _discover_sym_groups()

# Tolerance for comparing two rotations that were both derived from sym_ops.
# 20x the precision floor the Relion starfiles impose (see
# SYM_OP_PRECISION_DEG): the operators are only closed as a group to ~4.6e-5
# deg in the worst case (T), so machine-precision tolerances are not available
# here no matter how exact the code under test is.
SYM_TOL_DEG = 20 * SYM_OP_PRECISION_DEG

pytestmark = pytest.mark.skipif(
    not SYM_FILES, reason="No symmetry star files found in sifter.particle.data"
)


@pytest.fixture(scope="session")
def sym_ops_cache():
    """Compute sym_ops once per test session, keyed by sym group."""
    return {sym: generate_sym_ops(str(f)) for sym, f in SYM_FILES.items()}


@pytest.fixture(params=sorted(SYM_FILES.keys()))
def sym_group(request):
    """Parametrized fixture -- any test that requests this runs once per group."""
    return request.param


@pytest.fixture
def sym_ops(sym_group, sym_ops_cache):
    """Convenience: (n_ops, 3, 3) array for the current parametrized group."""
    return sym_ops_cache[sym_group]


def random_rotations(n, seed=None):
    return R.random(n, random_state=np.random.default_rng(seed)).as_matrix()


# ------------------------------------------------------------ fixture sanity checks

def test_sym_ops_are_valid_rotations(sym_ops, sym_group):
    """generate_sym_ops should produce proper rotation matrices."""
    I = np.eye(3)
    for idx, op in enumerate(sym_ops):
        np.testing.assert_allclose(
            op @ op.T, I, atol=1e-5,
            err_msg=f"[{sym_group}] op index {idx} is not orthogonal (R @ R.T != I)",
        )
        det = np.linalg.det(op)
        assert np.isclose(det, 1.0, atol=1e-5), (
            f"[{sym_group}] op index {idx} has det={det:.4f} (expected +1, "
            f"i.e. this is a reflection, not a proper rotation)"
        )


def test_sym_ops_form_closed_group(sym_ops, sym_group):
    """Every operator's inverse should also be present (within tolerance).
    The invariance test below relies on sym_ops being a genuine closed
    group -- this directly checks that assumption, most relevant for the
    larger/more complex icosahedral sets."""
    n = len(sym_ops)
    invs = np.transpose(sym_ops, (0, 2, 1))
    for idx, inv in enumerate(invs):
        d = geodesic_distance_SO3_matrix_batch(
            np.broadcast_to(inv, (n, 3, 3)), sym_ops, in_degrees=True
        )
        assert d.min() < SYM_TOL_DEG, (
            f"[{sym_group}] inverse of op index {idx} was not found in sym_ops "
            f"(closest match is {d.min():.2e} deg away, tolerance {SYM_TOL_DEG:.0e}, "
            f"group has {n} elements)"
        )


# --------------------------------------------------------- geodesic_distance_sym tests

def test_zero_distance_for_exact_symmetry_mate(sym_ops, sym_group):
    """R2 = R1 @ (random true op) -> sym-aware distance should be ~0,
    regardless of which group element was used to generate R2."""
    n_particles = 50
    R1 = random_rotations(n_particles, seed=0)
    op_idx = np.random.default_rng(1).integers(0, len(sym_ops), size=n_particles)
    R2 = R1 @ sym_ops[op_idx]

    d = geodesic_distance_symSO3_matrix_batch(R1, R2, sym_ops, in_degrees=True)
    bad = d > SYM_TOL_DEG
    np.testing.assert_allclose(
        d, 0.0, atol=SYM_TOL_DEG,
        err_msg=(
            f"[{sym_group}] exact symmetry mates did not yield zero distance for "
            f"{np.sum(bad)}/{n_particles} particle(s); max = {d.max():.4f} deg"
        ),
    )


def test_sym_distance_never_exceeds_naive_distance(sym_ops, sym_group):
    """Sym-aware distance is a min over a set that includes the identity,
    so it can never exceed the raw (no-symmetry) distance."""
    R1 = random_rotations(100, seed=2)
    R2 = random_rotations(100, seed=3)

    d_sym = geodesic_distance_symSO3_matrix_batch(R1, R2, sym_ops, in_degrees=True)
    d_naive = geodesic_distance_SO3_matrix_batch(R1, R2, in_degrees=True)

    bad = d_sym > d_naive + 1e-6
    assert not np.any(bad), (
        f"[{sym_group}] sym-aware distance exceeded naive distance for "
        f"{np.sum(bad)} particle(s); max excess = "
        f"{np.max(d_sym[bad] - d_naive[bad]):.4f} deg"
    )


def test_identity_only_group_matches_naive_distance():
    """Synthetic sanity check independent of file discovery."""
    sym_ops = np.eye(3)[None]
    R1, R2 = random_rotations(20, seed=4), random_rotations(20, seed=5)

    d_sym = geodesic_distance_symSO3_matrix_batch(R1, R2, sym_ops, in_degrees=True)
    d_naive = geodesic_distance_SO3_matrix_batch(R1, R2, in_degrees=True)
    np.testing.assert_allclose(
        d_sym, d_naive, atol=1e-6,
        err_msg="[identity-only, synthetic] sym-aware distance did not match naive distance",
    )


def test_c1_group_matches_naive_distance(sym_ops_cache):
    """Same check using the real generated C1 operator(s), if available."""
    if "C1" not in sym_ops_cache:
        pytest.skip("C1 symmetry file not found")
    sym_ops = sym_ops_cache["C1"]
    R1, R2 = random_rotations(20, seed=4), random_rotations(20, seed=5)

    d_sym = geodesic_distance_symSO3_matrix_batch(R1, R2, sym_ops, in_degrees=True)
    d_naive = geodesic_distance_SO3_matrix_batch(R1, R2, in_degrees=True)
    np.testing.assert_allclose(
        d_sym, d_naive, atol=1e-6,
        err_msg="[C1] sym-aware distance did not match naive distance for identity-only group",
    )


def test_invariant_to_choice_of_representative(sym_ops, sym_group):
    """Replacing R1 or R2 by an arbitrary symmetry mate must not change
    the result (double-coset invariance) -- the property that makes this
    function robust to particles landing in different asymmetric-unit
    copies. Depends on sym_ops being a closed group (see fixture checks
    above)."""
    n_particles = 30
    R1, R2 = random_rotations(n_particles, seed=6), random_rotations(n_particles, seed=7)
    d_ref = geodesic_distance_symSO3_matrix_batch(R1, R2, sym_ops, in_degrees=True)

    rng = np.random.default_rng(8)
    g1 = sym_ops[rng.integers(0, len(sym_ops), size=n_particles)]
    g2 = sym_ops[rng.integers(0, len(sym_ops), size=n_particles)]
    d_alt = geodesic_distance_symSO3_matrix_batch(R1 @ g1, R2 @ g2, sym_ops, in_degrees=True)

    diff = np.abs(d_ref - d_alt)
    np.testing.assert_allclose(
        d_ref, d_alt, atol=SYM_TOL_DEG,
        err_msg=(
            f"[{sym_group}] distance changed after replacing R1/R2 with symmetry "
            f"mates; max discrepancy = {diff.max():.4f} deg (check group closure)"
        ),
    )


def test_matches_bruteforce_reference(sym_ops, sym_group):
    """Independent (non-vectorized) reference computation via scipy
    Rotation composition, to guard against vectorization bugs. Also
    guards against a vacuously-zero test suite, since unrelated random
    R1/R2 generically have a nonzero minimum distance."""
    n_particles = 10
    R1 = random_rotations(n_particles, seed=10)
    R2 = random_rotations(n_particles, seed=11)  # unrelated -> nonzero distances

    d = geodesic_distance_symSO3_matrix_batch(R1, R2, sym_ops, in_degrees=True)

    expected = np.empty(n_particles)
    for i in range(n_particles):
        r1 = R.from_matrix(R1[i])
        best = np.inf
        for op in sym_ops:
            r2_alt = R.from_matrix(R2[i] @ op)
            angle = np.degrees((r1.inv() * r2_alt).magnitude())
            best = min(best, angle)
        expected[i] = best

    diff = np.abs(d - expected)
    np.testing.assert_allclose(
        d, expected, atol=SYM_TOL_DEG,
        err_msg=(
            f"[{sym_group}] vectorized result disagreed with brute-force reference; "
            f"max discrepancy = {diff.max():.4f} deg"
        ),
    )
    assert np.all(expected > 1e-3), (
        f"[{sym_group}] test is vacuous -- all brute-force distances are ~0"
    )


def test_degrees_flag_respected(sym_ops, sym_group):
    R1 = random_rotations(5, seed=12)
    R2 = random_rotations(5, seed=13)

    d_deg = geodesic_distance_symSO3_matrix_batch(R1, R2, sym_ops, in_degrees=True)
    d_rad = geodesic_distance_symSO3_matrix_batch(R1, R2, sym_ops, in_degrees=False)
    np.testing.assert_allclose(
        d_rad, np.radians(d_deg), atol=1e-8,
        err_msg=f"[{sym_group}] in_degrees=False output inconsistent with in_degrees=True",
    )


def test_single_particle_input(sym_ops, sym_group):
    R1 = random_rotations(1, seed=9)
    R2 = R1 @ sym_ops[len(sym_ops) // 2][None]
    d = geodesic_distance_symSO3_matrix_batch(R1, R2, sym_ops, in_degrees=True)
    np.testing.assert_allclose(
        d, 0.0, atol=SYM_TOL_DEG,
        err_msg=f"[{sym_group}] single-particle batch failed (d = {d})",
    )


# ------------------------------------------------- return_average edge cases

def test_average_supports_broadcast_R2(sym_ops, sym_group):
    """R2 is documented as broadcastable to R1. The distance always honored
    that; the return_average path used to index a length-1 array with a
    length-N mask and raise IndexError."""
    R1 = random_rotations(5, seed=20)
    R2 = random_rotations(1, seed=21)

    d, avg = geodesic_distance_symSO3_matrix_batch(
        R1, R2, sym_ops, in_degrees=True, return_average=True
    )
    assert d.shape == (5,), f"[{sym_group}] distance shape {d.shape}, expected (5,)"
    assert avg.shape == (5, 3, 3), f"[{sym_group}] average shape {avg.shape}"

    d_tiled, avg_tiled = geodesic_distance_symSO3_matrix_batch(
        R1, np.broadcast_to(R2, R1.shape).copy(), sym_ops,
        in_degrees=True, return_average=True,
    )
    np.testing.assert_allclose(d, d_tiled, atol=1e-12)
    np.testing.assert_allclose(avg, avg_tiled, atol=1e-12)


def test_average_matches_explicit_midpoint(sym_ops, sym_group):
    """The returned average must be the geodesic midpoint of R1 and the
    winning symmetry mate of R2 -- i.e. equidistant from both."""
    R1, R2 = random_rotations(20, seed=22), random_rotations(20, seed=23)
    d, avg = geodesic_distance_symSO3_matrix_batch(
        R1, R2, sym_ops, in_degrees=True, return_average=True
    )
    d1 = geodesic_distance_SO3_matrix_batch(avg, R1, in_degrees=True)
    d2 = geodesic_distance_symSO3_matrix_batch(avg, R2, sym_ops, in_degrees=True)
    # not loosened to SYM_TOL_DEG: both legs are computed from the same
    # sym_ops, so the operator error cancels and this stays at ~1e-13
    np.testing.assert_allclose(
        d1, d / 2.0, atol=1e-6,
        err_msg=f"[{sym_group}] average is not halfway from R1",
    )
    np.testing.assert_allclose(
        d2, d / 2.0, atol=1e-6,
        err_msg=f"[{sym_group}] average is not halfway from R2",
    )


def test_average_falls_back_to_R2_when_no_operator_wins():
    """With an empty sym_ops no operator ever beats the running best, so
    every row keeps its seed value. That seed used to be uninitialized
    memory, which could masquerade as a valid rotation; it must now be R2
    itself, giving the plain (identity-operator) midpoint."""
    R1 = random_rotations(4, seed=24)
    R2 = random_rotations(4, seed=25)

    d, avg = geodesic_distance_symSO3_matrix_batch(
        R1, R2, np.empty((0, 3, 3)), in_degrees=True, return_average=True
    )
    assert np.all(np.isinf(d)), "empty sym_ops should leave distances at inf"
    np.testing.assert_allclose(
        avg, geodesic_midpoint_pairs(R1, R2), atol=1e-12,
        err_msg="empty sym_ops did not fall back to the identity-operator midpoint",
    )


def test_nan_input_fails_loudly_rather_than_returning_garbage():
    """A NaN makes every `angles < best` comparison False, so that row is
    never assigned a winning mate. It used to keep uninitialized memory and
    come back as a plausible-looking rotation matrix; now the NaN is carried
    through and surfaces as an error from the midpoint decomposition."""
    R1 = random_rotations(4, seed=24)
    R2 = random_rotations(4, seed=25)
    R2[1] = np.nan
    ops = np.eye(3)[None]

    # distance alone is still well-defined and flags the bad row
    d = geodesic_distance_symSO3_matrix_batch(R1, R2, ops, in_degrees=True)
    assert np.isinf(d[1]), "a NaN row should report an unresolved (inf) distance"
    assert np.all(np.isfinite(d[[0, 2, 3]])), "clean rows should be unaffected"

    with pytest.raises(np.linalg.LinAlgError):
        geodesic_distance_symSO3_matrix_batch(
            R1, R2, ops, in_degrees=True, return_average=True
        )


def test_input_not_mutated(sym_ops, sym_group):
    """best_R2_alt is seeded from R2; make sure it is a copy, not a view."""
    R1, R2 = random_rotations(6, seed=26), random_rotations(6, seed=27)
    R2_before = R2.copy()
    geodesic_distance_symSO3_matrix_batch(
        R1, R2, sym_ops, in_degrees=True, return_average=True
    )
    np.testing.assert_array_equal(
        R2, R2_before, err_msg=f"[{sym_group}] R2 was mutated in place"
    )
