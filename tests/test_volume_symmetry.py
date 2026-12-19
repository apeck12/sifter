import json
import os

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

import sifter.volume.symmetry as S
from sifter.dataio.mrc import save_mrc, load_mrc
from sifter.particle.rotation import euler_to_matrix_batch
from sifter.particle.symmetry import sym_ops_from_group
from sifter.routines.symmetry import symmetry, _parse_ns, _generator_verdicts
from sifter.volume.align import apply_rigid_transform, load_transform

N = 32
APIX = 6.0
MASK = dict(radius=60.0, edge_width=24.0)


def _ring_map(kind="D7", n=N, apix=APIX, shift_xyz=(0.0, 0.0, 0.0), order=7):
    """
    GroEL-like test object: two rings of `order` chiral subunits (a body and a
    side lobe) at z = +-24 A, built in (x, y, z) Angstrom and stored as a
    (z, y, x) array. D7: the lower ring is the 2-fold (about x) image of the
    upper one. C7: the lower ring has another radius and twist, so only the
    7-fold about z holds.
    """
    g = (np.arange(n) - n / 2.0) * apix
    zz, yy, xx = np.meshgrid(g, g, g, indexing="ij")
    centres = []
    for k in range(order):
        a = 2 * np.pi * k / order
        for r, da, z in ((45.0, 0.0, 24.0), (36.0, 0.35, 30.0)):
            centres.append((r * np.cos(a + da), r * np.sin(a + da), z))
    upper = np.array(centres)
    if kind == "D7":
        lower = upper * np.array([1, -1, -1])
    else:
        rot = Rotation.from_euler("z", 21.0, degrees=True).as_matrix()
        lower = (rot @ (upper * np.array([0.8, 0.8, -1])).T).T
    vol = np.zeros((n, n, n))
    for x, y, z in np.vstack([upper, lower]) + np.asarray(shift_xyz):
        vol += np.exp(-((xx - x) ** 2 + (yy - y) ** 2 + (zz - z) ** 2) / (2 * 7.0 ** 2))
    return vol


def _setup(vol, filt="lp15"):
    v, apix_w = S.prepare_map(vol, APIX, filt, APIX)
    return [S.spline_coefficients(v)], S.ScoringGrid.sphere(v.shape[0], apix_w, **MASK)


@pytest.mark.parametrize("sym", ["C2", "D2", "D7", "T", "O", "I2"])
def test_group_operators_match_relion(sym):
    els, _ = S.group_operators(sym)
    star = [S.xyz_to_zyx(R) for R in sym_ops_from_group(sym) if not np.allclose(R, np.eye(3), atol=1e-6)]
    assert len(els) == len(star)
    for a in els:
        assert min(np.abs(a - b).max() for b in star) < 1e-5


def test_group_classes():
    _, c = S.group_operators("D7")
    assert {k: len(v) for k, v in c.items()} == {"Cn_z": 6, "C2_perp": 7}
    _, c = S.group_operators("O")
    assert {k: len(v) for k, v in c.items()} == {"C4_90": 6, "C4_180": 3, "C3_120": 8, "C2_180": 6}
    els, _ = S.group_operators("D5")
    full = [np.eye(3)] + list(els)
    for a in full:                      # closed under products
        for b in full:
            assert min(np.abs(a @ b - c).max() for c in full) < 1e-10


def test_frame_from_relion_reproduces_relion_resampling():
    """sifter's (R, t) must give exactly Relion's aligned map out(r) = v(A^T r + com), (x, y, z) about n // 2."""
    rng = np.random.default_rng(3)
    vol = _ring_map("C7") + 0.1 * rng.standard_normal((N,) * 3)
    euler, com = (37.0, 64.0, -112.0), np.array([1.3, -0.7, 2.1])
    A = euler_to_matrix_batch(np.array([euler]))[0]
    g = np.arange(N) - N // 2
    zz, yy, xx = np.meshgrid(g, g, g, indexing="ij")
    r = np.stack([xx.ravel(), yy.ravel(), zz.ravel()])
    src = A.T @ r + com[:, None] + N // 2
    relion = map_coordinates(vol, src[::-1], order=3, mode="constant").reshape(vol.shape)
    R, t = S.frame_from_relion(com, euler, vol.shape)
    ours = apply_rigid_transform(vol, R, t, order=3)
    assert np.allclose(ours, relion, atol=1e-8)
    with pytest.raises(ValueError):
        S.frame_from_relion(com, euler, (N + 1,) * 3)


def test_parse_relion_align_log(tmp_path):
    p = tmp_path / "x.log"
    p.write_text(" Center of mass: x= 0.5 y= -1.25 z= 2\n The refined solution is ROT = 1 TILT = 2 PSI = 3 DIFF2= 0.8\n"
                 " The refined solution is ROT = 10 TILT = 20 PSI = 30 DIFF2= 0.7\n")
    com, euler = S.parse_relion_align_log(p)
    assert np.allclose(com, [0.5, -1.25, 2.0]) and euler == (10.0, 20.0, 30.0)


def test_test_a_classes_separate_d7_from_c7():
    els, cls = S.group_operators("D7")
    for kind, perp_high in (("D7", True), ("C7", False)):
        coefs, grid = _setup(_ring_map(kind))
        sc = S.group_scores(S.element_scores(coefs[0], grid, np.eye(3), np.zeros(3), els), cls)
        assert sc["class:Cn_z"] > 0.95
        assert (sc["class:C2_perp"] > 0.95) == perp_high


@pytest.mark.parametrize("order", [5, 7])
def test_test_b_picks_n(order):
    coefs, grid = _setup(_ring_map("C7", order=order))
    els, cls = S.group_operators("C2")
    st = S.frame_statistics(coefs, grid, np.eye(3), np.zeros(3), els, cls, ns=range(2, 10))
    shares = {n: st[f"B:m:S{n}"] for n in range(2, 10)}
    assert max(shares, key=shares.get) == order


def test_harmonic_shares_pure_harmonic():
    theta = np.arange(0.0, 360.0, 2.0)
    c, s = S.harmonic_shares(np.cos(np.radians(7 * theta)), theta, 360.0, m_max=24, ns=(2, 7))
    assert np.isclose(c[6], 0.5) and np.isclose(s[7], 1.0) and np.isclose(s[2], 0.0)


def test_search_recovers_centre_and_axis():
    """A D7 map off-centre along its axis and tilted: the RT search must find the centre."""
    shift_xyz = np.array([0.0, 0.0, 9.0])                 # Angstrom, along the axis
    tilt = Rotation.from_euler("x", 3.0, degrees=True).as_matrix()
    vol = _ring_map("D7", shift_xyz=shift_xyz)
    vol = apply_rigid_transform(vol, S.xyz_to_zyx(tilt), np.zeros(3), order=3)
    coefs, grid = _setup(vol)
    els, cls = S.group_operators("D7")
    s0 = S.group_score(coefs[0], grid, np.eye(3), np.zeros(3), els)
    R, t, info = S.refine_frame(coefs[0], grid, np.eye(3), np.zeros(3), els, mode="RT",
                                max_rot=6.0, max_shift=3.0, axial_range=3.0, axial_step=0.25)
    assert s0 < 0.8 and info["score"] > 0.95
    centre_zyx = -t * APIX                                # symmetry centre in input coordinates
    assert np.linalg.norm(centre_zyx - S.xyz_to_zyx(tilt) @ shift_xyz[::-1]) < 1.5
    assert S.frame_distance(np.eye(3), R) == pytest.approx(3.0, abs=1.0)


def test_null_summary():
    out = S.null_summary(0.5, [0.1, 0.2, 0.6, 0.3])
    assert out["p"] == pytest.approx(2 / 5) and out["p_null_ge"] == pytest.approx(1 / 4)
    assert out["z"] == pytest.approx((0.5 - 0.3) / np.std([0.1, 0.2, 0.6, 0.3], ddof=1))
    assert np.isnan(S.null_summary(0.5, [])["z"])


def test_frame_distance_modulo_group():
    els, _ = S.group_operators("O")
    R = Rotation.from_euler("zyz", [20, 40, 70], degrees=True).as_matrix()
    assert S.frame_distance(R, els[3] @ R, els, principal_axis=False) < 1e-6
    assert S.frame_distance(R, els[3] @ R, None, principal_axis=False) > 1.0


@pytest.mark.parametrize("sym,gens", [("C7", ["Cn_z"]), ("D7", ["Cn_z", "C2_perp"]), ("D2", ["Cn_z", "C2_perp"]),
                                      ("T", ["C3_120", "C2_180"]), ("O", ["C4_90", "C3_120"]),
                                      ("I2", ["C5_72", "C3_120"])])
def test_generator_classes(sym, gens):
    assert S.generator_classes(sym) == gens
    _, classes = S.group_operators(sym)
    assert set(gens) <= set(classes)


def test_element_table():
    els, cls = S.group_operators("O")
    rows = pd.DataFrame(S.element_table(els, cls))
    c4 = rows[rows["cls"] == "C4_90"]
    assert len(c4) == 6 and (c4["angle"] == 90).all()
    axes = c4[["frame_axis_z", "frame_axis_y", "frame_axis_x"]].to_numpy()
    assert np.allclose(np.sort(np.abs(axes), axis=1), [0, 0, 1])     # on the coordinate axes


def test_class_axes():
    els, cls = S.group_operators("O")
    ax = S.class_axes(els, cls)
    assert {k: [len(m) for _, m in v] for k, v in ax.items()} == {
        "C4_90": [2, 2, 2], "C4_180": [1, 1, 1], "C3_120": [2, 2, 2, 2], "C2_180": [1] * 6}
    els, cls = S.group_operators("D7")
    assert [len(v) for v in S.class_axes(els, cls).values()] == [1, 7]


@pytest.mark.parametrize("strong,expected", [((0,), 1), ((0, 1), 2), ((0, 1, 2), 3), ((), 0)])
def test_ranked_axes_count(strong, expected):
    """O's 4-folds: only the axes given a high score are 'present'; the ranked test counts them."""
    els, cls = S.group_operators("O")
    axes = S.class_axes(els, cls)["C4_90"]
    rng = np.random.default_rng(1)
    nulls = [{f"E:{i}": rng.normal(0.1, 0.03) for i in range(len(els))} for _ in range(400)]
    obs = {f"E:{i}": 0.1 for i in range(len(els))}
    for k in strong:
        for i in axes[k][1]:
            obs[f"E:{i}"] = 0.5
    rows = S.axis_rows(obs, nulls, els, cls, np.eye(3), frame="searched")
    rank = [r for r in rows if r["kind"] == "rank" and r["cls"] == "C4_90"]
    assert [r["rank"] for r in rank] == [1, 2, 3]
    assert S.axes_present(rank, alpha=0.01) == expected
    per_axis = [r for r in rows if r["kind"] == "axis" and r["cls"] == "C4_90"]
    assert sorted(r["axis"] for r in per_axis if r["score"] > 0.4) == sorted(strong)


def test_parse_ns():
    assert _parse_ns("2-4,7") == (2, 3, 4, 7)


@pytest.mark.parametrize("null", ["matched", "unrefined"])
def test_scan_cli(tmp_path, null):
    rng = np.random.default_rng(0)
    maps = {"ring": _ring_map("D7"), "noise": rng.standard_normal((N,) * 3)}
    aligned = tmp_path / "aligned_default"
    aligned.mkdir()
    args = []
    for label, vol in maps.items():
        p = str(tmp_path / f"{label}.mrc")
        save_mrc(p, vol.astype(np.float32), apix=APIX)
        args += ["--volume", p, "--label", label]
        for G in ("D7", "C7"):
            (aligned / f"{label}_{G}.log").write_text(
                " Center of mass: x= 0 y= 0 z= 0\n The refined solution is ROT = 0 TILT = 0 PSI = 0 DIFF2= 0\n")
            save_mrc(str(aligned / f"{label}_{G}.mrc"), vol.astype(np.float32), apix=APIX)
    out = tmp_path / "out"
    res = CliRunner().invoke(symmetry, ["scan", *args, "--control", "noise", "--groups", "D7,C7",
                                        "--aligned", f"default={aligned}", "--filter", "lp15",
                                        "--mask_radius", "60", "--mask_edge_width", "24", "--search", "T",
                                        "--null", null, "--nnull", "3", "--ns", "5-8", "--procs", "1",
                                        "--output", str(out)])
    assert res.exit_code == 0, res.output
    sc = pd.read_csv(out / "scores.tsv", sep="\t")
    assert set(sc["map"]) == {"ring", "noise"} and set(sc["group"]) == {"D7", "C7"}
    assert set(sc["subset"]) == ({"all", "excl"} if null == "matched" else {"all"})
    assert set(sc["frame"]) == ({"searched"} if null == "matched" else {"searched", "start"})
    a = sc[(sc["stat"] == "group") & (sc["group"] == "D7") & (sc["subset"] == "all") & (sc["frame"] == "searched")]
    assert a.set_index("map")["score"]["ring"] > 0.9 > a.set_index("map")["score"]["noise"]
    fr = pd.read_csv(out / "frames.tsv", sep="\t")
    assert (fr["align_check_cc"] > 0.99).all()
    for f in ("summary_A.tsv", "summary_B.tsv", "ring/null_samples.tsv.gz", "ring/profiles_D7.npz"):
        assert (out / f).exists()
    el = pd.read_csv(out / "elements.tsv", sep="\t")
    e = el[(el["map"] == "ring") & (el["group"] == "D7") & (el["frame"] == "searched") & (el["subset"] == "all")]
    assert len(e) == 13 and (e["score"] > 0.9).all()
    assert set(e["cls"]) == {"Cn_z", "C2_perp"} and set(e["angle"].round()) == {51, 103, 154, 180}
    gen = pd.read_csv(out / "summary_generators.tsv", sep="\t").set_index(["map", "group"])
    assert gen.loc[("ring", "D7"), "generators"] == "Cn_z,C2_perp"
    assert gen.loc[("ring", "D7"), "score_weakest"] > 0.9 > gen.loc[("noise", "D7"), "score_weakest"]
    assert "Generators" in res.output
    ax = pd.read_csv(out / "axes.tsv", sep="\t")
    r = ax[(ax["map"] == "ring") & (ax["group"] == "D7") & (ax["frame"] == "searched") & (ax["subset"] == "all")]
    assert set(r.groupby("cls")["n_axes"].first().items()) == {("Cn_z", 1), ("C2_perp", 7)}
    assert len(r[r["kind"] == "rank"]) == 8 and len(r[r["kind"] == "axis"]) == 8
    # 3 null frames: p cannot reach the default --axes_p, and summarize says so
    assert "cannot fall below" in res.output
    res2 = CliRunner().invoke(symmetry, ["summarize", "--output", str(out), "--axes_p", "0.3"])
    assert res2.exit_code == 0, res2.output
    pres = pd.read_csv(out / "summary_axes.tsv", sep="\t").set_index(["map", "scored", "cls"])
    assert pres.loc[("ring", "D7", "C2_perp"), "present"] == 7      # p floor 1/4 here; counting is tested above
    gen = pd.read_csv(out / "summary_generators.tsv", sep="\t").set_index(["map", "group"])
    assert gen.loc[("ring", "D7"), "axes_present"] == "Cn_z 1/1; C2_perp 7/7"
    assert json.load(open(out / "noise" / "map.json"))["role"] == "control"
    tr = load_transform(out / "ring" / "ring_D7_frame.npz")
    assert tr["shape"] == (N,) * 3 and np.allclose(tr["R"], np.eye(3), atol=1e-6)


def test_scan_cli_rejects_bad_frame(tmp_path):
    vol = _ring_map("C7")
    p = str(tmp_path / "m.mrc")
    save_mrc(p, vol.astype(np.float32), apix=APIX)
    (tmp_path / "m_C7.log").write_text(
        " Center of mass: x= 0 y= 0 z= 0\n The refined solution is ROT = 0 TILT = 40 PSI = 0 DIFF2= 0\n")
    save_mrc(str(tmp_path / "m_C7.mrc"), vol.astype(np.float32), apix=APIX)
    res = CliRunner().invoke(symmetry, ["scan", "--volume", p, "--groups", "C7", "--aligned", f"d={tmp_path}",
                                        "--mask_radius", "60", "--nnull", "1",
                                        "--output", str(tmp_path / "out")])
    assert res.exit_code != 0 and "does not reproduce" in res.output


def _group_map(elements_zyx, n=N, apix=APIX):
    """A map with exactly the symmetry of the given elements (ZYX): images of a chiral motif under them."""
    motif = np.array([[30.0, 12.0, 5.0], [22.0, 25.0, -8.0], [10.0, 30.0, 18.0]])      # ZYX Angstrom
    g = (np.arange(n) - n / 2.0) * apix
    zz, yy, xx = np.meshgrid(g, g, g, indexing="ij")
    vol = np.zeros((n, n, n))
    for R in [np.eye(3)] + list(elements_zyx):
        for z, y, x in motif @ R.T:
            vol += np.exp(-((zz - z) ** 2 + (yy - y) ** 2 + (xx - x) ** 2) / (2 * 4.0 ** 2))
    return vol


def test_spherical_mask_default_edge():
    m = S.spherical_mask(64, 2.0, radius=40.0)
    c = 32
    assert m[c, c, c + 20] == 1.0 and m[c, c, c + 24] == 0.0 and 0 < m[c, c, c + 22] < 1
    with pytest.raises(ValueError):
        S.spherical_mask(64, 2.0, radius=40.0, edge_width=0.0)


@pytest.mark.parametrize("sub,frame,count", [("T", "O", 1), ("C4", "O", 3), ("D4", "O", 3), ("D2", "O", 4),
                                             ("C2", "O", 9), ("D3", "O", 4), ("I2", "O", 0), ("T", "I2", 5),
                                             ("O", "O", 1), ("C7", "D7", 1), ("C2", "D7", 7), ("D2", "D4", 2)])
def test_subgroup_embeddings(sub, frame, count):
    Ps = S.subgroup_embeddings(sub, frame)
    assert len(Ps) == count
    F, _ = S.group_operators(frame)
    H, _ = S.group_operators(sub)
    for P in Ps:
        for g in H:
            assert min(np.abs(P @ g @ P.T - f).max() for f in F) < 1e-4


def test_frame_group_scores_subgroups_in_supergroup_frame():
    """T-only map in O's frame: T (as O's subgroup) scores ~1, O's +-90 deg class does not; RELION's own T
    orientation would not fit, so the embedding must not be the identity. C4 about x: best 4-fold axis found."""
    O, _ = S.group_operators("O")
    P_T = S.subgroup_embeddings("T", "O")[0]
    T_rel, _ = S.group_operators("T")
    T_in_O = [P_T @ g @ P_T.T for g in T_rel]
    C4x = [S.xyz_to_zyx(Rotation.from_euler("x", a, degrees=True).as_matrix()) for a in (90, 180, 270)]
    starts = {"O": {"id": (np.eye(3), np.zeros(3))}}
    kw = dict(mask_radius=60.0, mask_edge_width=24.0, filt="lp15", target_apix=APIX, search="none",
              nnull=4, null="unrefined", ns=(2, 3, 4), log=lambda s: None)
    out = {}
    for name, els in (("O", O), ("T", T_in_O), ("C4x", C4x)):
        res = S.scan_map({"merged": _group_map(els)}, APIX, starts, groups={"O": ["T", "C4", "I2"]}, **kw)
        sc = pd.DataFrame(res["scores"])
        sc = sc[(sc["test"] == "A") & (sc["frame"] == "searched") & (sc["subset"] == "all")]
        out[name] = sc.set_index(["group", "stat"])["score"]
        out[name + "_emb"] = {G: res["chosen"][("O", G)]["embedding"] for G in ("T", "C4")}
        out[name + "_gen"] = _generator_verdicts(
            sc.assign(role="map", map=name, scored=sc["group"])).set_index("group")
        assert not sc.set_index("group").loc["I2", "embedded"].iloc[0]
    assert out["O"][("O", "group")] > 0.95 and out["O"][("T", "group")] > 0.95
    # T's elements fit exactly; O's extra elements (the +-90 deg 4-folds) clearly do not
    assert out["T"][("T", "group")] > 0.99 and out["T"][("O", "class:C3_120")] > 0.99
    # the generator reading: for the T-only map, O's weakest generator is the +-90 deg 4-fold class
    assert out["T_gen"].loc["O", "weakest"] == "C4_90" and out["T_gen"].loc["T", "score_weakest"] > 0.99
    assert out["T"][("O", "class:C4_90")] < out["T"][("T", "group")] - 0.25
    assert out["C4x"][("C4", "group")] > 0.95 and out["C4x_emb"]["C4"] != 0
    assert out["C4x"][("O", "class:C3_120")] < out["C4x"][("C4", "group")] - 0.25


def test_scan_cli_frame_group(tmp_path):
    O, _ = S.group_operators("O")
    p = str(tmp_path / "oct.mrc")
    save_mrc(p, _group_map(O).astype(np.float32), apix=APIX)
    (tmp_path / "oct_O.log").write_text(
        " Center of mass: x= 0 y= 0 z= 0\n The refined solution is ROT = 0 TILT = 0 PSI = 0 DIFF2= 0\n")
    out = tmp_path / "out"
    res = CliRunner().invoke(symmetry, ["scan", "--volume", p, "--groups", "T,D4", "--frame_group", "O",
                                        "--aligned", f"d={tmp_path}", "--filter", "lp15", "--mask_radius", "60",
                                        "--search", "none", "--null", "unrefined", "--nnull", "3",
                                        "--ns", "2-4", "--procs", "1", "--output", str(out)])
    assert res.exit_code == 0, res.output
    sc = pd.read_csv(out / "scores.tsv", sep="\t")
    assert set(sc["group"]) == {"O", "T", "D4"} and set(sc["frame_group"]) == {"O"}
    for f in ("oct_O_frame.npz", "oct_T_in_O_frame.npz", "oct_D4_in_O_frame.npz", "profiles_T_in_O.npz"):
        assert (out / "oct" / f).exists()
    assert "T_in_O" in res.output
