import json
import os

import numpy as np
import pandas as pd
import pytest
import starfile
from click.testing import CliRunner
from copick.impl.filesystem import CopickRootFSSpec
from scipy.spatial.transform import Rotation

from sifter.approach.refine3d import process_replicates
from sifter.dataio.copicker import (match_run_names, suggest_run_prefix, find_existing_picks,
                                    map_runs_to_copick)
from sifter.particle.select import select_reliable_particles
from sifter.routines.select import select

PREFIX = "sess_"
RUNS = ["Position_1", "Position_10", "Position_10_2"]
XDIM, YDIM, ZDIM, APIX, DIAMETER = 200, 200, 100, 10.0, 50.0
N_PER_RUN, K = 40, 3


@pytest.fixture
def copick_config(tmp_path):
    """A filesystem copick project with three runs and one pickable object."""
    root_dir = tmp_path / "copick"
    root_dir.mkdir()
    cfg = {
        "name": "test", "description": "test", "version": "1.14.0", "config_type": "filesystem",
        "overlay_root": f"local://{root_dir}", "overlay_fs_args": {"auto_mkdir": True},
        "pickable_objects": [{"name": "GroEL", "is_particle": True, "label": 1,
                              "color": [100, 100, 100, 255], "radius": 75.0}],
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    root = CopickRootFSSpec.from_file(str(path))
    for r in RUNS:
        root.new_run(r)
    return str(path)


@pytest.fixture
def refine_stars(tmp_path):
    """
    K replicate refinement starfiles. Half the particles agree closely across
    runs (reliable), half are scattered (unreliable); run names carry a session
    prefix that the copick project does not.
    """
    rng = np.random.default_rng(0)
    n = N_PER_RUN * len(RUNS)
    tomo = np.repeat([PREFIX + r for r in RUNS], N_PER_RUN)
    names = [f"{t}/{i}" for i, t in enumerate(tomo)]
    # keep particles well inside the box: centred coordinates within +-(half box - 2 * diameter)
    half = np.array([XDIM, YDIM, ZDIM]) * APIX / 2 - 2 * DIAMETER
    base_xyz = rng.uniform(-half, half, size=(n, 3))
    base_R = Rotation.random(n, random_state=1)
    reliable = np.arange(n) % 2 == 0
    paths = []
    for k in range(K):
        noise_c = np.where(reliable[:, None], 0.5, 40.0) * rng.normal(size=(n, 3))
        noise_r = np.where(reliable[:, None], 0.5, 40.0) * rng.normal(size=(n, 3))
        R = Rotation.from_rotvec(np.radians(noise_r)) * base_R
        eul = R.inv().as_euler("ZYZ", degrees=True)
        xyz = base_xyz + noise_c
        df = pd.DataFrame({
            "rlnTomoName": tomo, "rlnTomoParticleName": names,
            "rlnCenteredCoordinateXAngst": xyz[:, 0], "rlnCenteredCoordinateYAngst": xyz[:, 1],
            "rlnCenteredCoordinateZAngst": xyz[:, 2],
            "rlnOriginXAngst": 0.0, "rlnOriginYAngst": 0.0, "rlnOriginZAngst": 0.0,
            "rlnAngleRot": eul[:, 0], "rlnAngleTilt": eul[:, 1], "rlnAnglePsi": eul[:, 2],
        })
        p = tmp_path / f"run{k}_data.star"
        # real Relion-5 files carry an optics block too; a lone block would be read back as a bare frame
        starfile.write({"optics": pd.DataFrame({"rlnOpticsGroup": [1]}), "particles": df}, str(p))
        paths.append(str(p))
    return paths


def _args(stars, config, *extra):
    args = ["reliable", "--particle", "GroEL", "--diameter", str(DIAMETER), "--ctol", "10",
            "--rtol", "10", "--xdim", str(XDIM), "--ydim", str(YDIM), "--zdim", str(ZDIM),
            "--pixel_size", str(APIX), "--config", config, "--user_id", "tester"]
    for s in stars:
        args += ["--refine_star", s]
    return args + list(extra)


def _copick_points(config, run, session="c10r10", user="tester"):
    root = CopickRootFSSpec.from_file(config)
    picks = root.get_run(run).get_picks(object_name="GroEL", user_id=user, session_id=session)
    return picks[0].points if picks else None


def test_match_run_names_and_prefix_suggestion():
    copick = ["Position_1", "Position_10", "Position_10_1"]
    mapping, unmatched = match_run_names(["s_Position_1", "s_Position_10_1"], copick, "s_")
    assert mapping == {"s_Position_1": "Position_1", "s_Position_10_1": "Position_10_1"} and not unmatched
    _, unmatched = match_run_names(["s_Position_1", "Position_10"], copick)
    assert unmatched == ["s_Position_1"]
    # longest suffix wins, so 'Position_10_1' is not read as prefix 's_Position_10_' + ...
    assert suggest_run_prefix(["s_Position_10_1", "s_Position_1"], copick) == "s_"
    assert suggest_run_prefix(["a_Position_1", "b_Position_10"], copick) is None
    assert suggest_run_prefix(["s_Unknown"], copick) is None
    # names with no copick counterpart (tomograms absent from the project) do not block inference
    assert suggest_run_prefix(["s_Position_1", "s_Unknown"], copick) == "s_"


def test_map_runs_to_copick():
    copick = ["Position_1", "Position_10"]
    picks = pd.DataFrame({"run": ["s_Position_1", "s_Position_10", "s_Unknown", "s_Position_1"],
                          "x": [1.0, 2.0, 3.0, 4.0]})
    # prefix inferred, unknown run dropped, index reset, input untouched
    out, info = map_runs_to_copick(picks, copick)
    assert list(out.run) == ["Position_1", "Position_10", "Position_1"] and list(out.x) == [1.0, 2.0, 4.0]
    assert list(out.index) == [0, 1, 2]
    assert info == {"prefix": "s_", "unmatched": ["s_Unknown"], "n_dropped": 1}
    assert picks.run.iloc[0] == "s_Position_1"
    # explicit prefix is used as given; inference can be disabled
    out, info = map_runs_to_copick(picks, copick, strip_prefix="s_")
    assert info["prefix"] == "s_" and len(out) == 3
    out, info = map_runs_to_copick(picks, copick, infer_prefix=False)
    assert info["prefix"] is None and out.empty and info["n_dropped"] == 4
    # names that already match are left alone
    out, info = map_runs_to_copick(pd.DataFrame({"run": ["Position_1"]}), copick)
    assert list(out.run) == ["Position_1"] and info["prefix"] is None and info["n_dropped"] == 0


def test_unmatched_run_names_fail_before_writing(refine_stars, copick_config, tmp_path):
    out = str(tmp_path / "out")
    res = CliRunner().invoke(select, _args(refine_stars, copick_config, "--output", out))
    assert res.exit_code != 0
    assert "--strip_prefix 'sess_'" in res.output
    assert not os.path.exists(out)
    root = CopickRootFSSpec.from_file(copick_config)
    assert find_existing_picks(root, "GroEL", "tester", "c10r10") == []
    assert sorted(r.name for r in root.runs) == sorted(RUNS)      # no phantom runs created


def test_reliable_selection_written_to_copick_and_csv(refine_stars, copick_config, tmp_path):
    out = str(tmp_path / "out")
    res = CliRunner().invoke(select, _args(refine_stars, copick_config, "--strip_prefix", PREFIX,
                                           "--output", out))
    assert res.exit_code == 0, res.output

    picks = process_replicates(refine_stars, XDIM, YDIM, ZDIM, APIX, DIAMETER)
    expected = select_reliable_particles(picks, 10, 10)
    assert 0 < len(expected) < len(picks)

    base = os.path.join(out, "GroEL_tester_c10r10")
    for suffix in ("_all.csv", ".csv", ".png", ".json"):
        assert os.path.isfile(base + suffix), suffix
    sel = pd.read_csv(base + ".csv")
    assert len(sel) == len(expected)
    assert sel.run.str.startswith(PREFIX).all()                # CSV keeps the starfile names
    assert len(pd.read_csv(base + "_all.csv")) == len(picks)

    n_copick = 0
    for r in RUNS:
        pts = _copick_points(copick_config, r)
        exp = expected[expected.run == PREFIX + r]
        assert (pts is None and exp.empty) or len(pts) == len(exp)
        if pts:
            n_copick += len(pts)
            np.testing.assert_allclose(sorted(p.location.x for p in pts), sorted(exp.x), atol=1e-3)
            assert any(not np.allclose(np.array(p.transformation_)[:3, :3], np.eye(3)) for p in pts)
    assert n_copick == len(expected)


def test_existing_picks_require_overwrite_and_stale_runs_are_cleared(refine_stars, copick_config):
    run = CliRunner()
    first = _args(refine_stars, copick_config, "--strip_prefix", PREFIX)
    assert run.invoke(select, first).exit_code == 0
    n_before = len(_copick_points(copick_config, RUNS[0]))

    res = run.invoke(select, first)
    assert res.exit_code != 0 and "--overwrite" in res.output

    # drop the run holding RUNS[0]'s particles: with --overwrite its old picks must be emptied
    stars_wo = []
    for i, s in enumerate(refine_stars):
        star = starfile.read(s, always_dict=True)
        star["particles"] = star["particles"][star["particles"].rlnTomoName != PREFIX + RUNS[0]]
        p = s.replace(".star", "_wo.star")
        starfile.write(star, p)
        stars_wo.append(p)
    res = run.invoke(select, _args(stars_wo, copick_config, "--strip_prefix", PREFIX,
                                   "--overwrite", "--omit_eulers"))
    assert res.exit_code == 0, res.output
    assert n_before > 0 and _copick_points(copick_config, RUNS[0]) == []
    pts = _copick_points(copick_config, RUNS[1])
    assert pts and all(np.allclose(np.array(p.transformation_)[:3, :3], np.eye(3)) for p in pts)


def test_names_sanitized_and_session_default(refine_stars, copick_config):
    # repeated options: click keeps the last value
    res = CliRunner().invoke(select, _args(refine_stars, copick_config, "--strip_prefix", PREFIX,
                                           "--ctol", "12.5", "--user_id", "my_user"))
    assert res.exit_code == 0, res.output
    assert "stores user_id 'my_user' as 'my-user'" in res.output
    assert _copick_points(copick_config, RUNS[1], session="c12.5r10", user="my-user")


def test_input_validation(refine_stars, copick_config):
    res = CliRunner().invoke(select, _args(refine_stars[:1], copick_config))
    assert res.exit_code != 0 and "at least 2" in res.output
    res = CliRunner().invoke(select, _args(refine_stars, copick_config, "--sym_ops", "X9"))
    assert res.exit_code != 0 and "X9" in res.output
    res = CliRunner().invoke(select, _args(refine_stars, copick_config, "--particle", "Ribosome"))
    assert res.exit_code != 0 and "not a pickable object" in res.output
    # a quoted glob expands to the individual runs
    pattern = os.path.join(os.path.dirname(refine_stars[0]), "run*_data.star")
    res = CliRunner().invoke(select, _args([pattern], copick_config, "--strip_prefix", PREFIX))
    assert res.exit_code == 0, res.output
    assert "processing 3 refinement runs" in res.output


def test_runs_missing_from_copick(refine_stars, copick_config, tmp_path):
    # rename one tomogram to a run the copick project does not have
    stars = []
    for s in refine_stars:
        star = starfile.read(s, always_dict=True)
        star["particles"]["rlnTomoName"] = star["particles"]["rlnTomoName"].replace(
            PREFIX + RUNS[2], PREFIX + "Position_99")
        p = s.replace(".star", "_missing.star")
        starfile.write(star, p)
        stars.append(p)
    res = CliRunner().invoke(select, _args(stars, copick_config, "--strip_prefix", PREFIX))
    assert res.exit_code != 0 and "'Position_99'" in res.output and "--skip_missing_runs" in res.output
    root = CopickRootFSSpec.from_file(copick_config)
    assert find_existing_picks(root, "GroEL", "tester", "c10r10") == []

    out = str(tmp_path / "out")
    res = CliRunner().invoke(select, _args(stars, copick_config, "--strip_prefix", PREFIX,
                                           "--skip_missing_runs", "--output", out))
    assert res.exit_code == 0, res.output
    assert "leaving" in res.output and "'Position_99'" in res.output
    root = CopickRootFSSpec.from_file(copick_config)
    assert sorted(r.name for r in root.runs) == sorted(RUNS)      # no phantom run created
    assert (pd.read_csv(os.path.join(out, "GroEL_tester_c10r10.csv")).run == PREFIX + "Position_99").any()
    assert _copick_points(copick_config, RUNS[0]) and _copick_points(copick_config, RUNS[2]) is None
