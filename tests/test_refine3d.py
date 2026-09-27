import re
import warnings
import numpy as np
import pandas as pd
import pytest
from importlib.resources import files
from scipy.spatial.transform import Rotation as R

from sifter.approach.refine3d import (
    consensus_rotations_medoid_altmin,
    reliability_from_multiple,
    reliability_from_pairs,
)
from sifter.particle.rotation import (
    euler_to_matrix_batch,
    geodesic_distance_SO3_euler_batch,
    geodesic_distance_SO3_matrix_batch,
    geodesic_distance_symSO3_matrix_batch,
)
from sifter.particle.symmetry import SYM_OP_PRECISION_DEG, generate_sym_ops

# Both functions are compared against each other, and both derive their
# orientations from sym_ops, so the Relion starfile precision floor applies.
SYM_TOL_DEG = 20 * SYM_OP_PRECISION_DEG

N_PARTICLES = 150


def _discover_sym_groups():
    groups = {}
    for f in files("sifter.particle.data").glob("expand_*.star"):
        match = re.search(r"expand_([A-Za-z]+\d*)\.star", f.name)
        if match:
            groups[match.group(1)] = f
    return groups


SYM_FILES = _discover_sym_groups()


@pytest.fixture(scope="module")
def sym_ops_cache():
    return {sym: generate_sym_ops(str(f)) for sym, f in SYM_FILES.items()}


@pytest.fixture(params=[None] + sorted(SYM_FILES.keys()))
def sym_case(request, sym_ops_cache):
    """None (no symmetry) plus one case per available symmetry group."""
    if request.param is None:
        return "none", None
    return request.param, sym_ops_cache[request.param]


def make_runs(n=N_PARTICLES, k=2, scatter_deg=3.0, shift=2.0, seed=0, sym_ops=None):
    """
    k replicate runs of the same n particles, each perturbed from a common
    truth. Zero-padded particle names so that the name-sorted order used by
    reliability_from_pairs matches the input order, making the two functions
    row-comparable.
    """
    rng = np.random.default_rng(seed)
    names = [f"p{i:05d}" for i in range(n)]
    truth_e = R.random(n, random_state=rng).inv().as_euler('ZYZ', degrees=True)
    truth_R = euler_to_matrix_batch(truth_e)
    truth_xyz = rng.normal(size=(n, 3)) * 100

    dfs = {}
    for run in range(k):
        pert = R.from_rotvec(rng.normal(size=(n, 3)) * np.radians(scatter_deg) / np.sqrt(3))
        Rk = truth_R @ pert.as_matrix()
        if sym_ops is not None:
            # each run independently lands in an arbitrary symmetry copy
            Rk = Rk @ sym_ops[rng.integers(0, len(sym_ops), size=n)]
        e = R.from_matrix(Rk).inv().as_euler('ZYZ', degrees=True)
        xyz = truth_xyz + rng.normal(size=(n, 3)) * shift
        dfs[run] = pd.DataFrame({
            'rlnTomoParticleName': names, 'run': ['r'] * n,
            'x': xyz[:, 0], 'y': xyz[:, 1], 'z': xyz[:, 2],
            'rot': e[:, 0], 'tilt': e[:, 1], 'psi': e[:, 2],
        })
    return dfs


# ------------------------------------------------- the K=2 convergence check

def test_multiple_matches_pairs_at_K2(sym_case):
    """
    reliability_from_multiple must reduce exactly to reliability_from_pairs
    when there are only two runs. This is what makes ctol/rtol transferable
    between the two code paths, and it pins the error-scale convention: mean
    pairwise distance, not mean distance to the consensus (which would be
    half as large).
    """
    sym, ops = sym_case
    dfs = make_runs(k=2, seed=1, sym_ops=ops)

    pair = reliability_from_pairs(dfs[0], dfs[1], sym_ops=ops)
    mult = reliability_from_multiple(dfs, sym_ops=ops)

    np.testing.assert_allclose(
        mult.cerror.values, pair.cerror.values, rtol=0, atol=1e-9,
        err_msg=f"[{sym}] cerror disagrees between the two functions at K=2",
    )
    np.testing.assert_allclose(
        mult.rerror.values, pair.rerror.values, rtol=0, atol=SYM_TOL_DEG,
        err_msg=f"[{sym}] rerror disagrees between the two functions at K=2",
    )
    np.testing.assert_allclose(
        mult[['x', 'y', 'z']].values, pair[['x', 'y', 'z']].values, atol=1e-9,
        err_msg=f"[{sym}] consensus position disagrees at K=2",
    )
    # orientations are only defined up to symmetry, so compare as rotations
    d = geodesic_distance_SO3_euler_batch(
        mult[['rot', 'tilt', 'psi']].values,
        pair[['rot', 'tilt', 'psi']].values,
        sym_ops=ops,
    )
    assert d.max() < SYM_TOL_DEG, (
        f"[{sym}] consensus orientation disagrees at K=2 by {d.max():.2e} deg"
    )


def test_scale_is_full_pairwise_distance_not_half(sym_case):
    """
    Guard the convention explicitly: at K=2 the reported rerror is the whole
    inter-run distance. The superseded implementation reported half of it.
    """
    sym, ops = sym_case
    dfs = make_runs(k=2, seed=2, sym_ops=ops)
    mult = reliability_from_multiple(dfs, sym_ops=ops)

    R1 = euler_to_matrix_batch(dfs[0][['rot', 'tilt', 'psi']].values)
    R2 = euler_to_matrix_batch(dfs[1][['rot', 'tilt', 'psi']].values)
    expected = (geodesic_distance_SO3_matrix_batch(R1, R2) if ops is None
                else geodesic_distance_symSO3_matrix_batch(R1, R2, ops))
    np.testing.assert_allclose(
        mult.rerror.values, expected, atol=SYM_TOL_DEG,
        err_msg=f"[{sym}] rerror is not the full inter-run distance",
    )

    xyz = [dfs[k][['x', 'y', 'z']].values for k in (0, 1)]
    np.testing.assert_allclose(
        mult.cerror.values, np.linalg.norm(xyz[0] - xyz[1], axis=1), atol=1e-9,
        err_msg=f"[{sym}] cerror is not the full inter-run distance",
    )


# ---------------------------------------------------- consensus_fn behaviour

def test_consensus_recovers_symmetry_copies(sym_case):
    """
    Runs that are exact symmetry mates of one another describe the same
    orientation, so the consensus must sit on that orientation and every
    pairwise residual must vanish.
    """
    sym, ops = sym_case
    if ops is None:
        pytest.skip("symmetry-specific")
    rng = np.random.default_rng(3)
    n = 60
    base = R.random(n, random_state=rng).as_matrix()
    stack = np.array([base @ ops[rng.integers(0, len(ops), size=n)] for _ in range(4)])

    Rbar, aligned = consensus_rotations_medoid_altmin(stack, sym_ops=ops)
    for k in range(len(stack)):
        d = geodesic_distance_SO3_matrix_batch(aligned[k], aligned[0])
        assert d.max() < SYM_TOL_DEG, (
            f"[{sym}] run {k} not aligned onto a common copy ({d.max():.2e} deg)"
        )
    d = geodesic_distance_symSO3_matrix_batch(Rbar, base, ops)
    assert d.max() < SYM_TOL_DEG, (
        f"[{sym}] consensus is not the shared orientation ({d.max():.2e} deg)"
    )


def test_consensus_invariant_to_run_order(sym_case):
    """
    Medoid initialization is a property of the set, not of which run happens
    to be listed first -- this is the whole point of not anchoring on run 0.
    """
    sym, ops = sym_case
    dfs = make_runs(k=4, scatter_deg=8.0, seed=4, sym_ops=ops)
    stack = np.array([euler_to_matrix_batch(dfs[k][['rot', 'tilt', 'psi']].values)
                      for k in dfs])

    Rbar_a, _ = consensus_rotations_medoid_altmin(stack, sym_ops=ops)
    Rbar_b, _ = consensus_rotations_medoid_altmin(stack[::-1], sym_ops=ops)

    d = (geodesic_distance_SO3_matrix_batch(Rbar_a, Rbar_b) if ops is None
         else geodesic_distance_symSO3_matrix_batch(Rbar_a, Rbar_b, ops))
    assert d.max() < SYM_TOL_DEG, (
        f"[{sym}] consensus depends on run ordering ({d.max():.2e} deg)"
    )


def test_error_scale_stable_across_K(sym_case):
    """
    The mean-pairwise convention was chosen because it does not drift with the
    number of runs; mean-distance-to-consensus grows ~38% from K=2 to K=12 for
    identical data quality. Same underlying scatter at K=2 and K=6 must give
    the same rerror to within sampling noise.
    """
    sym, ops = sym_case
    err = {}
    for k in (2, 6):
        dfs = make_runs(n=400, k=k, scatter_deg=5.0, seed=5, sym_ops=ops)
        err[k] = reliability_from_multiple(dfs, sym_ops=ops).rerror.mean()
    ratio = err[6] / err[2]
    assert 0.9 < ratio < 1.1, (
        f"[{sym}] rerror scale drifts with K: {err[2]:.3f} (K=2) vs "
        f"{err[6]:.3f} (K=6), ratio {ratio:.3f}"
    )


def test_requires_at_least_two_runs():
    dfs = make_runs(k=2, seed=6)
    with pytest.raises(ValueError, match="at least 2 runs"):
        reliability_from_multiple({0: dfs[0]})


def test_output_schema_matches_pairs():
    """Downstream (select_reliable_particles, omit_edge_particles) depends on
    these column names, so both producers must agree."""
    dfs = make_runs(k=3, seed=7)
    mult = reliability_from_multiple(dfs)
    pair = reliability_from_pairs(dfs[0], dfs[1])
    assert list(mult.columns) == list(pair.columns)
    assert len(mult) == N_PARTICLES


# ------------------------------------------------------- sym passthrough

def test_sym_ops_from_group_round_trip(sym_case):
    """process_replicates resolves a point-group name to the same operators
    the tests build directly from the starfile."""
    from sifter.particle.symmetry import sym_ops_from_group
    sym, ops = sym_case
    if ops is None:
        pytest.skip("no symmetry")
    np.testing.assert_array_equal(sym_ops_from_group(sym), ops)


def test_sym_ops_from_group_rejects_unknown():
    from sifter.particle.symmetry import sym_ops_from_group
    with pytest.raises(ValueError, match="no symmetry expansion file"):
        sym_ops_from_group("C99")


def test_process_replicates_passes_sym_through(monkeypatch, sym_ops_cache):
    """The sym argument must reach reliability_from_multiple as operators,
    not be silently dropped -- symmetry was previously unreachable from this
    entry point."""
    import sifter.approach.refine3d as refine3d

    dfs = make_runs(k=3, seed=8, sym_ops=sym_ops_cache["O"])
    captured = {}

    def fake_convert(rs, global_shifts=None):
        return dfs[int(rs)]

    def fake_omit(df, *args, **kwargs):
        return df

    monkeypatch.setattr("sifter.dataio.relion.convert_from_relion5", fake_convert)
    monkeypatch.setattr("sifter.particle.select.omit_edge_particles", fake_omit)

    real = refine3d.reliability_from_multiple

    def spy(d, sym_ops=None, **kw):
        captured['sym_ops'] = sym_ops
        return real(d, sym_ops=sym_ops, **kw)

    monkeypatch.setattr(refine3d, "reliability_from_multiple", spy)

    args = (["0", "1", "2"], 100, 100, 100, 1.0, 1.0)
    refine3d.process_replicates(*args, sym="O")
    np.testing.assert_array_equal(captured['sym_ops'], sym_ops_cache["O"])

    refine3d.process_replicates(*args)
    assert captured['sym_ops'] is None


def test_process_replicates_sym_changes_result(monkeypatch, sym_ops_cache):
    """End to end: with runs scattered across symmetry copies, passing sym
    must collapse rerror to the true scatter rather than leaving it large."""
    import sifter.approach.refine3d as refine3d

    dfs = make_runs(k=3, scatter_deg=3.0, seed=9, sym_ops=sym_ops_cache["O"])
    monkeypatch.setattr("sifter.dataio.relion.convert_from_relion5",
                        lambda rs, global_shifts=None: dfs[int(rs)])
    monkeypatch.setattr("sifter.particle.select.omit_edge_particles",
                        lambda df, *a, **k: df)

    args = (["0", "1", "2"], 100, 100, 100, 1.0, 1.0)
    with_sym = refine3d.process_replicates(*args, sym="O").rerror.mean()
    without = refine3d.process_replicates(*args).rerror.mean()

    assert with_sym < 10.0, f"sym-aware rerror should track the 3 deg scatter, got {with_sym:.2f}"
    assert without > 3 * with_sym, (
        f"sym-blind rerror should be far larger, got {without:.2f} vs {with_sym:.2f}"
    )


# --------------------------------------------- chordal vs geodesic at K=2

def test_chordal_mean_equals_geodesic_midpoint_at_K2():
    """
    reliability_from_pairs builds its consensus with the geodesic (SLERP)
    midpoint; consensus_rotations_medoid_altmin uses the chordal mean. For
    two rotations these are the same point -- both are the normalized
    quaternion sum -- which is why the two functions agree at K=2.
    """
    from sifter.particle.rotation import chordal_mean_batch, geodesic_midpoint_pairs
    rng = np.random.default_rng(11)
    A = R.random(500, random_state=rng).as_matrix()
    B = R.random(500, random_state=rng).as_matrix()

    chord = chordal_mean_batch(np.stack([A, B]))
    geod = geodesic_midpoint_pairs(A, B)
    d = geodesic_distance_SO3_matrix_batch(chord, geod)
    assert d.max() < 1e-4, f"chordal mean != geodesic midpoint at K=2 ({d.max():.2e} deg)"

    # and it really is the midpoint: equidistant from both inputs
    gap = np.abs(geodesic_distance_SO3_matrix_batch(chord, A)
                 - geodesic_distance_SO3_matrix_batch(chord, B))
    assert gap.max() < 1e-6, f"chordal mean is not equidistant from A and B ({gap.max():.2e})"


# --------------------------------------------------------- Karcher variant

def _karcher_reference(stack, iters=300, init=None):
    """Slow, per-sample, unvectorized Karcher mean for cross-checking."""
    M = stack[0].copy() if init is None else init.copy()
    for _ in range(iters):
        rv = np.array([R.from_matrix(M.T @ stack[k]).as_rotvec()
                       for k in range(len(stack))]).mean(axis=0)
        M = M @ R.from_rotvec(rv).as_matrix()
    return M


def _clustered_stack(n=200, k=4, scatter_deg=5.0, seed=0):
    rng = np.random.default_rng(seed)
    Rt = R.random(n, random_state=rng).as_matrix()
    return np.stack([
        Rt @ R.from_rotvec(rng.normal(size=(n, 3)) * np.radians(scatter_deg) / np.sqrt(3)).as_matrix()
        for _ in range(k)
    ])


def _obj_geodesic(M, stack):
    return sum(geodesic_distance_SO3_matrix_batch(np.broadcast_to(M, s.shape), s) ** 2
               for s in stack)


def _obj_frobenius(M, stack):
    return sum(((np.broadcast_to(M, s.shape) - s) ** 2).sum(axis=(1, 2)) for s in stack)


@pytest.mark.parametrize("scatter", [5.0, 45.0])
def test_each_mean_minimizes_its_own_objective(scatter):
    """The whole point of offering both: Karcher wins on summed squared
    geodesic distance, chordal wins on summed squared Frobenius distance."""
    from sifter.particle.rotation import chordal_mean_batch, karcher_mean_batch
    stack = _clustered_stack(scatter_deg=scatter, seed=20)
    c, k = chordal_mean_batch(stack), karcher_mean_batch(stack)

    assert _obj_geodesic(k, stack).sum() <= _obj_geodesic(c, stack).sum() + 1e-9, \
        "Karcher mean did not minimize the geodesic objective"
    assert _obj_frobenius(c, stack).sum() <= _obj_frobenius(k, stack).sum() + 1e-9, \
        "chordal mean did not minimize the Frobenius objective"


def test_karcher_equals_chordal_at_K2():
    """At K=2 both means are the geodesic midpoint, so the Karcher variant
    reduces to reliability_from_pairs for exactly the same reason."""
    from sifter.particle.rotation import chordal_mean_batch, karcher_mean_batch
    rng = np.random.default_rng(21)
    stack = np.stack([R.random(500, random_state=rng).as_matrix(),
                      R.random(500, random_state=rng).as_matrix()])
    d = geodesic_distance_SO3_matrix_batch(karcher_mean_batch(stack),
                                           chordal_mean_batch(stack))
    assert d.max() < 1e-4, f"Karcher != chordal at K=2 ({d.max():.2e} deg)"


def test_karcher_reaches_a_critical_point():
    """At the Karcher mean the tangent-space residuals must sum to zero --
    that is the defining first-order condition."""
    from sifter.particle.rotation import karcher_mean_batch
    for scatter in (2.0, 45.0):
        stack = _clustered_stack(scatter_deg=scatter, seed=22)
        M = karcher_mean_batch(stack)
        rel = np.swapaxes(M, -1, -2)[None] @ stack
        g = R.from_matrix(rel.reshape(-1, 3, 3)).as_rotvec().reshape(
            len(stack), len(M), 3).mean(axis=0)
        resid = np.degrees(np.linalg.norm(g, axis=1)).max()
        assert resid < 1e-6, f"not converged at scatter={scatter}: residual {resid:.2e} deg"


def test_karcher_matches_unvectorized_reference_when_clustered():
    """Agreement with a slow per-sample implementation, for inputs inside the
    ball where the Karcher mean is unique. Outside it the mean is genuinely
    non-unique and the starting point decides the answer, so agreement with
    an arbitrarily initialized reference is not a meaningful requirement --
    see test_karcher_init_finds_better_optimum."""
    from sifter.particle.rotation import karcher_mean_batch
    for scatter in (2.0, 10.0, 45.0):
        stack = _clustered_stack(n=60, scatter_deg=scatter, seed=23)
        mine = karcher_mean_batch(stack)
        slow = np.array([_karcher_reference(stack[:, n]) for n in range(stack.shape[1])])
        d = geodesic_distance_SO3_matrix_batch(mine, slow)
        assert d.max() < 1e-3, f"scatter={scatter}: max diff {d.max():.2e} deg"


@pytest.mark.parametrize("seed", [24, 25, 26])
def test_karcher_init_finds_better_optimum(seed):
    """Starting from the chordal mean rather than an arbitrary run is not a
    speed knob: on widely scattered input, where the Karcher mean is not
    unique, it reaches a better optimum.

    This is an aggregate property, not a per-sample guarantee -- the problem
    is non-convex, so neither starting point dominates everywhere. Measured
    over 8 seeds x 60 cases: chordal init won the total every time and won or
    tied 56-60 of 60 individually.
    """
    from sifter.particle.rotation import karcher_mean_batch
    rng = np.random.default_rng(seed)
    n = 60
    stack = np.stack([R.random(n, random_state=rng).as_matrix() for _ in range(4)])
    mine = _obj_geodesic(karcher_mean_batch(stack), stack)
    naive = _obj_geodesic(
        np.array([_karcher_reference(stack[:, i]) for i in range(n)]), stack)

    assert mine.sum() < naive.sum(), (
        f"chordal init gave a worse total objective: {mine.sum():.1f} vs {naive.sum():.1f}"
    )
    regressions = (mine > naive + 1e-9).sum()
    assert regressions <= n // 10, (
        f"chordal init lost on {regressions}/{n} samples, more than expected"
    )


def test_karcher_consensus_matches_pairs_at_K2(sym_case):
    """The Karcher consensus_fn must satisfy the same K=2 reduction as the
    default, for every symmetry group."""
    from sifter.approach.refine3d import consensus_rotations_medoid_altmin_karcher
    sym, ops = sym_case
    dfs = make_runs(k=2, seed=25, sym_ops=ops)

    pair = reliability_from_pairs(dfs[0], dfs[1], sym_ops=ops)
    mult = reliability_from_multiple(
        dfs, sym_ops=ops, consensus_fn=consensus_rotations_medoid_altmin_karcher
    )
    np.testing.assert_allclose(
        mult.rerror.values, pair.rerror.values, atol=SYM_TOL_DEG,
        err_msg=f"[{sym}] Karcher variant rerror disagrees with pairs at K=2",
    )
    d = geodesic_distance_SO3_euler_batch(
        mult[['rot', 'tilt', 'psi']].values,
        pair[['rot', 'tilt', 'psi']].values, sym_ops=ops,
    )
    assert d.max() < SYM_TOL_DEG, (
        f"[{sym}] Karcher variant consensus disagrees with pairs at K=2 "
        f"({d.max():.2e} deg)"
    )


def test_default_is_still_chordal(sym_case):
    """Switching the mean must change only the consensus orientation, not
    rerror -- and the default must remain the chordal variant."""
    from sifter.approach.refine3d import (consensus_rotations_medoid_altmin,
                                          consensus_rotations_medoid_altmin_karcher)
    sym, ops = sym_case
    dfs = make_runs(k=4, scatter_deg=5.0, seed=26, sym_ops=ops)

    default = reliability_from_multiple(dfs, sym_ops=ops)
    chordal = reliability_from_multiple(
        dfs, sym_ops=ops, consensus_fn=consensus_rotations_medoid_altmin)
    karcher = reliability_from_multiple(
        dfs, sym_ops=ops, consensus_fn=consensus_rotations_medoid_altmin_karcher)

    pd.testing.assert_frame_equal(default, chordal)
    np.testing.assert_allclose(
        karcher.rerror.values, chordal.rerror.values, atol=SYM_TOL_DEG,
        err_msg=f"[{sym}] rerror should not depend on the choice of mean",
    )


# ------------------------------------------------- name-based row alignment

def _named(names, seed=0, k=2):
    """k runs over an explicit list of particle names."""
    n = len(names)
    rng = np.random.default_rng(seed)
    Rt = R.random(n, random_state=rng)
    xyz0 = rng.normal(size=(n, 3)) * 100
    out = {}
    for j in range(k):
        e = (Rt * R.from_rotvec(rng.normal(size=(n, 3)) * np.radians(4.0) / np.sqrt(3))
             ).inv().as_euler('ZYZ', degrees=True)
        x = xyz0 + rng.normal(size=(n, 3)) * 3.0
        out[j] = pd.DataFrame({
            'rlnTomoParticleName': list(names), 'run': ['r'] * n,
            'x': x[:, 0], 'y': x[:, 1], 'z': x[:, 2],
            'rot': e[:, 0], 'tilt': e[:, 1], 'psi': e[:, 2],
        })
    return out


def test_agreement_holds_when_names_do_not_sort_into_input_order():
    """p0, p1, p10, p2 ... sorts differently from input order. Before the
    functions shared an alignment step, this alone made them disagree."""
    dfs = _named([f"p{i}" for i in range(12)], seed=1)
    pd.testing.assert_frame_equal(reliability_from_pairs(dfs[0], dfs[1]),
                                  reliability_from_multiple(dfs))


def test_agreement_holds_when_a_run_is_reordered():
    """A run whose rows are permuted must still be matched particle-by-name;
    positional matching silently paired unrelated particles."""
    dfs = _named([f"p{i:03d}" for i in range(10)], seed=3)
    dfs[1] = dfs[1].iloc[np.random.default_rng(0).permutation(10)].reset_index(drop=True)
    pd.testing.assert_frame_equal(reliability_from_pairs(dfs[0], dfs[1]),
                                  reliability_from_multiple(dfs))


def test_intersects_across_all_k_runs():
    dfs = _named([f"p{i:03d}" for i in range(20)], seed=5, k=3)
    dfs[1] = dfs[1].iloc[2:]        # drops p000, p001
    dfs[2] = dfs[2].iloc[:18]       # drops p018, p019
    with pytest.warns(UserWarning, match="dropped particles"):
        out = reliability_from_multiple(dfs)
    assert len(out) == 16


def test_reports_dropped_particles_per_run():
    dfs = _named([f"p{i:03d}" for i in range(20)], seed=5, k=3)
    dfs[1] = dfs[1].iloc[2:]
    dfs[2] = dfs[2].iloc[:18]
    with pytest.warns(UserWarning) as rec:
        reliability_from_multiple(dfs)
    msg = " ".join(str(w.message) for w in rec)
    assert "run 0 lost 4 of 20" in msg
    assert "run 1 lost 2 of 18" in msg
    assert "run 2 lost 2 of 18" in msg
    assert "16 particles common to all 3 runs" in msg


def test_reports_duplicate_particle_names():
    dfs = _named([f"p{i:03d}" for i in range(10)], seed=6)
    dfs[0] = pd.concat([dfs[0], dfs[0].iloc[:3]], ignore_index=True)
    with pytest.warns(UserWarning) as rec:
        out = reliability_from_multiple(dfs)
    msg = " ".join(str(w.message) for w in rec)
    assert "duplicate" in msg and "run 0 has 3" in msg
    assert len(out) == 10


def test_pairs_shares_the_same_alignment_reporting():
    """reliability_from_pairs routes through the same helper, so it reports
    the same problems rather than dropping particles silently."""
    dfs = _named([f"p{i:03d}" for i in range(10)], seed=6)
    dfs[0] = pd.concat([dfs[0], dfs[0].iloc[:3]], ignore_index=True)
    with pytest.warns(UserWarning) as rec:
        reliability_from_pairs(dfs[0], dfs[1])
    msg = " ".join(str(w.message) for w in rec)
    assert "duplicate" in msg and "run 0 has 3" in msg


def test_no_warning_when_nothing_is_dropped():
    dfs = _named([f"p{i:03d}" for i in range(10)], seed=7)
    with warnings.catch_warnings():
        warnings.simplefilter("error")       # any warning becomes a failure
        reliability_from_pairs(dfs[0], dfs[1])
        reliability_from_multiple(dfs)


@pytest.mark.parametrize("fn", ["pairs", "multiple"])
def test_missing_name_column_is_actionable(fn):
    dfs = _named([f"p{i:03d}" for i in range(10)], seed=8)
    stripped = {k: v.drop(columns=['rlnTomoParticleName']) for k, v in dfs.items()}
    with pytest.raises(KeyError, match="align_on=None"):
        if fn == "pairs":
            reliability_from_pairs(stripped[0], stripped[1])
        else:
            reliability_from_multiple(stripped)
    # ... and the documented opt-out works
    if fn == "pairs":
        assert len(reliability_from_pairs(stripped[0], stripped[1], align_on=None)) == 10
    else:
        assert len(reliability_from_multiple(stripped, align_on=None)) == 10


def test_no_common_particles_raises():
    a = _named([f"a{i}" for i in range(5)], seed=9)
    b = _named([f"b{i}" for i in range(5)], seed=10)
    with pytest.raises(ValueError, match="no particles are shared"):
        reliability_from_multiple({0: a[0], 1: b[1]})
