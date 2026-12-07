import os
import numpy as np
import pandas as pd
import pytest
import starfile
from click.testing import CliRunner
from scipy.spatial.transform import Rotation

import sifter.volume.align as align
from sifter.dataio.mrc import save_mrc, load_mrc
from sifter.particle.rotation import euler_to_matrix_batch, geodesic_distance_SO3_matrix
from sifter.routines.register import register, _parse_schedule, _make_labels

N = 40          # box size
APIX = 3.0      # Angstrom per voxel
R_TRUE = Rotation.from_euler('xyz', [35.0, -20.0, 50.0], degrees=True).as_matrix()
T_TRUE = np.array([1.5, -2.0, 1.0])


def _blobs(n=N, seed=1):
    """An asymmetric, smooth test object: a handful of Gaussians of varying size."""
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.meshgrid(*(np.arange(n) - n / 2.0,) * 3, indexing='ij')
    vol = np.zeros((n, n, n), np.float32)
    for _ in range(7):
        c = rng.uniform(-n / 5, n / 5, size=3)
        s = rng.uniform(1.5, 3.5)
        vol += rng.uniform(0.5, 1.5) * np.exp(
            -((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2) / (2 * s ** 2))
    return vol.astype(np.float32)


@pytest.fixture(scope="module")
def reference():
    return _blobs()


@pytest.fixture(scope="module")
def moving(reference):
    # the reference expressed in another frame: aligning it back must recover (R_TRUE, T_TRUE)
    return align.apply_rigid_transform(reference, R_TRUE, T_TRUE, order=3, inverse=True)


def test_inverse_round_trip(reference):
    fwd = align.apply_rigid_transform(reference, R_TRUE, T_TRUE, order=3)
    back = align.apply_rigid_transform(fwd, R_TRUE, T_TRUE, order=3, inverse=True)
    assert align.masked_zncc(back, reference) > 0.99


def test_compose_rigid_matches_sequential(reference):
    R2 = Rotation.from_euler('xyz', [-10.0, 5.0, 15.0], degrees=True).as_matrix()
    t2 = np.array([-1.0, 0.5, 2.0])
    seq = align.apply_rigid_transform(
        align.apply_rigid_transform(reference, R_TRUE, T_TRUE), R2, t2)
    Rc, tc = align.compose_rigid(R_TRUE, T_TRUE, R2, t2)
    once = align.apply_rigid_transform(reference, Rc, tc)
    assert align.masked_zncc(seq, once) > 0.99


def test_fourier_resize_round_trip(reference):
    back = align.fourier_resize(align.fourier_resize(reference, 2), 0.5)
    np.testing.assert_allclose(back, reference, atol=1e-4)


def test_masked_zncc_bool_and_weight_agree(reference, moving):
    m = align.reference_mask(reference)
    x, y = reference[m].astype(float), moving[m].astype(float)
    direct = np.mean((x - x.mean()) / x.std() * (y - y.mean()) / y.std())
    assert align.masked_zncc(reference, moving, m) == pytest.approx(direct, abs=1e-9)
    assert align.masked_zncc(reference, moving, m.astype(np.float32)) == pytest.approx(direct, abs=1e-9)
    assert align.masked_zncc(reference, reference, m) == pytest.approx(1.0)


@pytest.mark.parametrize("sym,expected", [
    (None, None), ("C1", None), ("c1", None), ("C7", 7), ("D7", 7), ("d2", 2),
    ("T", None), ("O", None), ("I", None), ("I2", None)])
def test_symmetry_axis_order(sym, expected):
    assert align.symmetry_axis_order(sym) == expected


@pytest.mark.parametrize("sym", ["X3", "C", "D0", "C-1"])
def test_symmetry_axis_order_invalid(sym):
    with pytest.raises(ValueError):
        align.symmetry_axis_order(sym)


def test_rotate_particles_composition():
    rng = np.random.default_rng(0)
    eulers = Rotation.random(20, random_state=1).inv().as_euler('ZYZ', degrees=True)
    df = pd.DataFrame(eulers, columns=align.ANGLE_COLUMNS)
    df["rlnOriginXAngst"] = rng.normal(size=20)
    out = align.rotate_particles(df, R_TRUE)
    R_xyz = align.volume_to_particle_rotation(R_TRUE)
    expected = euler_to_matrix_batch(eulers) @ R_xyz[None]
    np.testing.assert_allclose(euler_to_matrix_batch(out[align.ANGLE_COLUMNS].values),
                               expected, atol=1e-8)
    # only the angles change, and the input is not modified in place
    np.testing.assert_array_equal(out["rlnOriginXAngst"].values, df["rlnOriginXAngst"].values)
    np.testing.assert_array_equal(df[align.ANGLE_COLUMNS].values, eulers)
    # rotating back by the inverse restores the input orientations
    back = align.rotate_particles(out, R_TRUE.T)
    np.testing.assert_allclose(euler_to_matrix_batch(back[align.ANGLE_COLUMNS].values),
                               euler_to_matrix_batch(eulers), atol=1e-8)


def test_transform_io_round_trip(tmp_path):
    p = tmp_path / "t.npz"
    align.save_transform(p, R_TRUE, T_TRUE, apix=APIX, shape=(N, N, N), score=-1.0, roll=None)
    tr = align.load_transform(p)
    np.testing.assert_allclose(tr["R"], R_TRUE)
    np.testing.assert_allclose(tr["t"], T_TRUE)
    assert tr["apix"] == APIX and tr["shape"] == (N, N, N)
    with np.load(p) as d:
        np.testing.assert_allclose(d["R_xyz"], align.volume_to_particle_rotation(R_TRUE))
        assert "roll" not in d.files


def test_align_volume_recovers_transform(reference, moving):
    out = align.align_volume_to_reference(
        moving, reference, APIX, schedule=(15.0, None), n_coarse=300, top_k=4,
        device='cpu', return_volume=True)
    assert geodesic_distance_SO3_matrix(out["R"], R_TRUE) < 1.0
    assert np.linalg.norm(out["t"] - T_TRUE) < 0.5
    assert align.masked_zncc(out["aligned"], reference) > 0.98


def test_refine_alignment_masked_recovers_from_offset(reference, moving):
    R0 = Rotation.from_euler('xyz', [3.0, -2.0, 2.0], degrees=True).as_matrix() @ R_TRUE
    t0 = T_TRUE + np.array([0.8, -0.6, 0.5])
    mask = align.reference_mask(reference).astype(np.float32)
    out = align.refine_alignment_masked(
        moving, reference, APIX, R0, t0, mask=mask, schedule=(None,),
        restarts=1, device='cpu')
    assert geodesic_distance_SO3_matrix(out["R"], R_TRUE) < 1.0
    assert np.linalg.norm(out["t"] - T_TRUE) < 0.3
    assert out["dRot"] > 1.0 and out["score"] < -0.95


def test_refine_alignment_masked_rejects_bad_mask(reference, moving):
    with pytest.raises(ValueError):
        align.refine_alignment_masked(moving, reference, APIX, np.eye(3), np.zeros(3),
                                      mask=np.ones((N, N, N + 1)), device='cpu')


def test_parse_schedule():
    assert _parse_schedule("30,10,full") == [30.0, 10.0, None]
    assert _parse_schedule("10, -1") == [10.0, None]
    assert _parse_schedule("none") == [None]


def test_make_labels():
    assert _make_labels(["a/x.mrc", "b/y.mrc"], ()) == ["x", "y"]
    assert _make_labels(["r1/Refine3D/job3/run_class001.mrc", "r2/Refine3D/job9/run_class001.mrc"], ()) \
        == ["r1_Refine3D_job3_run_class001", "r2_Refine3D_job9_run_class001"]
    assert _make_labels(["a/x.mrc", "b/x.mrc"], ("p", "q")) == ["p", "q"]


def test_cli_volumes_and_apply(tmp_path, reference, moving):
    ref_path, mov_path = str(tmp_path / "ref.mrc"), str(tmp_path / "mov.mrc")
    save_mrc(ref_path, reference, apix=APIX)
    save_mrc(mov_path, moving, apix=APIX)
    mask_path = str(tmp_path / "mask.mrc")
    save_mrc(mask_path, align.reference_mask(reference).astype(np.float32), apix=APIX)
    eulers = Rotation.random(5, random_state=2).inv().as_euler('ZYZ', degrees=True)
    star_path = str(tmp_path / "run_data.star")
    starfile.write({"optics": pd.DataFrame({"rlnOpticsGroup": [1]}),
                    "particles": pd.DataFrame(eulers, columns=align.ANGLE_COLUMNS)}, star_path)

    out_dir = str(tmp_path / "out")
    runner = CliRunner()
    res = runner.invoke(register, [
        "volumes", "--reference", ref_path, "--volume", mov_path, "--starfile", star_path,
        "--label", "run1", "--output", out_dir, "--n_coarse", "300", "--top_k", "4",
        "--schedule", "15,full", "--upsample", "1", "--device", "cpu",
        "--round2", "--mask", mask_path, "--round2_schedule", "full", "--restarts", "1"])
    assert res.exit_code == 0, res.output
    for f in ("run1.mrc", "run1_transform.npz", "run1.star", "summary.tsv", "register_volumes.json"):
        assert os.path.isfile(os.path.join(out_dir, f)), f
    tr = align.load_transform(os.path.join(out_dir, "run1_transform.npz"))
    assert geodesic_distance_SO3_matrix(tr["R"], R_TRUE) < 1.0
    with np.load(os.path.join(out_dir, "run1_transform.npz")) as d:
        assert "R_zyx_round1" in d.files
    assert align.masked_zncc(load_mrc(os.path.join(out_dir, "run1.mrc")), reference) > 0.98
    star = starfile.read(os.path.join(out_dir, "run1.star"))
    np.testing.assert_allclose(
        euler_to_matrix_batch(star["particles"][align.ANGLE_COLUMNS].values),
        euler_to_matrix_batch(eulers) @ align.volume_to_particle_rotation(tr["R"])[None], atol=1e-5)

    # applying the saved transform to the same input reproduces the aligned map exactly
    app_dir = str(tmp_path / "applied")
    res = runner.invoke(register, [
        "apply", "--transform", os.path.join(out_dir, "run1_transform.npz"),
        "--volume", mov_path, "--starfile", star_path, "--output", app_dir,
        "--prefix", "run1_", "--upsample", "1"])
    assert res.exit_code == 0, res.output
    np.testing.assert_allclose(load_mrc(os.path.join(app_dir, "run1_mov.mrc")),
                               load_mrc(os.path.join(out_dir, "run1.mrc")), atol=1e-6)
    assert os.path.isfile(os.path.join(app_dir, "run1_run_data.star"))


def test_cli_rejects_mismatched_inputs(tmp_path, reference):
    ref_path, bad_path = str(tmp_path / "ref.mrc"), str(tmp_path / "bad.mrc")
    save_mrc(ref_path, reference, apix=APIX)
    save_mrc(bad_path, reference[:-2, :-2, :-2], apix=APIX)
    res = CliRunner().invoke(register, ["volumes", "--reference", ref_path, "--volume", bad_path,
                                        "--output", str(tmp_path / "o"), "--device", "cpu"])
    assert res.exit_code != 0 and "does not match" in res.output
    res = CliRunner().invoke(register, ["volumes", "--reference", ref_path, "--volume", ref_path,
                                        "--output", str(tmp_path / "o"), "--mask", ref_path])
    assert res.exit_code != 0 and "--round2" in res.output


def test_cli_warns_no_roll_for_polyhedral(tmp_path, reference):
    ref_path, bad_path = str(tmp_path / "ref.mrc"), str(tmp_path / "bad.mrc")
    save_mrc(ref_path, reference, apix=APIX)
    save_mrc(bad_path, reference[:-2, :-2, :-2], apix=APIX)   # fails fast after the warning
    res = CliRunner().invoke(register, ["volumes", "--reference", ref_path, "--volume", bad_path,
                                        "--output", str(tmp_path / "o"), "--sym_ops", "O",
                                        "--device", "cpu"])
    assert "only refined for Cn/Dn" in res.output
    res = CliRunner().invoke(register, ["volumes", "--reference", ref_path, "--volume", bad_path,
                                        "--output", str(tmp_path / "o"), "--sym_ops", "D7",
                                        "--device", "cpu"])
    assert "warning" not in res.output


def _write_inputs(tmp_path, reference, moving):
    ref_path, mov_path = str(tmp_path / "ref.mrc"), str(tmp_path / "mov.mrc")
    mask_path = str(tmp_path / "mask.mrc")
    save_mrc(ref_path, reference, apix=APIX)
    save_mrc(mov_path, moving, apix=APIX)
    save_mrc(mask_path, align.reference_mask(reference).astype(np.float32), apix=APIX)
    return ref_path, mov_path, mask_path


def test_cli_round2_from_init_transform_single_interpolation(tmp_path, reference, moving):
    ref_path, mov_path, mask_path = _write_inputs(tmp_path, reference, moving)
    # a "round-1" result a few degrees / voxels off the truth, as a saved transform
    R0 = Rotation.from_euler('xyz', [3.0, -2.0, 2.0], degrees=True).as_matrix() @ R_TRUE
    t0 = T_TRUE + np.array([0.8, -0.6, 0.5])
    init_path = str(tmp_path / "init_transform.npz")
    align.save_transform(init_path, R0, t0, apix=APIX, shape=(N, N, N), source=os.path.abspath(mov_path))

    out_dir = str(tmp_path / "out")
    res = CliRunner().invoke(register, [
        "volumes", "--reference", ref_path, "--volume", mov_path, "--label", "run1",
        "--init_transform", init_path, "--round2", "--mask", mask_path,
        "--round2_schedule", "full", "--restarts", "1", "--upsample", "2",
        "--output", out_dir, "--device", "cpu"])
    assert res.exit_code == 0, res.output
    assert "round 1 skipped" in res.output and "warning" not in res.output

    tr_path = os.path.join(out_dir, "run1_transform.npz")
    tr = align.load_transform(tr_path)
    assert geodesic_distance_SO3_matrix(tr["R"], R_TRUE) < 1.0
    assert np.linalg.norm(tr["t"] - T_TRUE) < 0.3
    with np.load(tr_path) as d:
        np.testing.assert_allclose(d["R_zyx_round1"], R0)
        np.testing.assert_allclose(d["t_zyx_round1"], t0)
        assert str(d["init_transform"]) == os.path.abspath(init_path)

    # the written map is exactly ONE resampling of the input under the final transform ...
    written = load_mrc(os.path.join(out_dir, "run1.mrc"))
    once = align.apply_rigid_transform(moving, tr["R"], tr["t"], order=3, upsample=2)
    np.testing.assert_allclose(written, once, atol=1e-6)
    # ... and not the two-step chain input -> round 1 -> round 2, which this test can tell apart
    Rc = tr["R"] @ R0.T
    tc = R0 @ (tr["t"] - t0)
    Rchk, tchk = align.compose_rigid(R0, t0, Rc, tc)
    np.testing.assert_allclose(Rchk, tr["R"], atol=1e-10)
    np.testing.assert_allclose(tchk, tr["t"], atol=1e-10)
    twice = align.apply_rigid_transform(
        align.apply_rigid_transform(moving, R0, t0, order=3, upsample=2), Rc, tc, order=3, upsample=2)
    assert np.abs(twice - once).max() > 100 * 1e-6


def test_cli_init_transform_validation(tmp_path, reference, moving):
    ref_path, mov_path, mask_path = _write_inputs(tmp_path, reference, moving)
    init_path = str(tmp_path / "init.npz")
    align.save_transform(init_path, R_TRUE, T_TRUE, apix=APIX, shape=(N, N, N),
                         source="/somewhere/else.mrc")
    base = ["volumes", "--reference", ref_path, "--volume", mov_path, "--output", str(tmp_path / "o"),
            "--device", "cpu"]
    res = CliRunner().invoke(register, base + ["--init_transform", init_path])
    assert res.exit_code != 0 and "--round2" in res.output
    res = CliRunner().invoke(register, base + ["--round2", "--init_transform", init_path,
                                               "--init_transform", init_path])
    assert res.exit_code != 0 and "init transforms" in res.output
    bad_box = str(tmp_path / "bad_box.npz")
    align.save_transform(bad_box, R_TRUE, T_TRUE, apix=APIX, shape=(N + 2,) * 3)
    res = CliRunner().invoke(register, base + ["--round2", "--init_transform", bad_box])
    assert res.exit_code != 0 and "does not match" in res.output
    # a transform recorded against a different map is allowed, but flagged
    res = CliRunner().invoke(register, base + ["--round2", "--init_transform", init_path,
                                               "--round2_schedule", "full", "--restarts", "0",
                                               "--upsample", "1"])
    assert res.exit_code == 0, res.output
    assert "was determined from /somewhere/else.mrc" in res.output
