import os
import json
import rich_click as click


@click.group()
def symmetry():
    """CLI routines for determining the point group of unsymmetrised maps."""
    pass


def _parse_list(text: str) -> list:
    return [tok.strip() for tok in text.split(",") if tok.strip()]


def _parse_ns(text: str) -> tuple:
    """'2-12' or '2,3,7' -> tuple of ints."""
    out = []
    for tok in _parse_list(text):
        if "-" in tok:
            a, b = (int(x) for x in tok.split("-", 1))
            out += list(range(a, b + 1))
        else:
            out.append(int(tok))
    if not out or min(out) < 2:
        raise click.BadParameter(f"--ns needs orders >= 2, got '{text}'")
    return tuple(sorted(set(out)))


def _parse_aligned(items: tuple) -> dict:
    """NAME=DIR pairs -> {name: dir}; a bare DIR is named after its basename."""
    out = {}
    for item in items:
        name, _, path = item.rpartition("=")
        name = name or os.path.basename(os.path.normpath(path))
        if name in out:
            raise click.BadParameter(f"--aligned: duplicate name '{name}'")
        if not os.path.isdir(path):
            raise click.BadParameter(f"--aligned: {path} is not a directory")
        out[name] = path
    return out


def _optional_paths(values: tuple, n: int, option: str) -> list:
    """Per-map optional paths: none given, or one per map with '-' for missing."""
    if not values:
        return [None] * n
    if len(values) != n:
        raise click.BadParameter(f"got {len(values)} {option} for {n} volumes (use '-' for none)")
    for v in values:
        if v != "-" and not os.path.isfile(v):
            raise click.BadParameter(f"{option}: {v} does not exist")
    return [None if v == "-" else v for v in values]


def _relion_starts(vol_shape, label, groups, aligned_dirs, pattern):
    """Frames (and Relion's aligned maps, where present) from relion_align_symmetry outputs."""
    from sifter.dataio.mrc import load_mrc
    from sifter.volume.symmetry import parse_relion_align_log, frame_from_relion

    starts, maps, sources = {}, {}, []
    for G in groups:
        starts[G], maps[G] = {}, {}
        for var, d in aligned_dirs.items():
            stem = os.path.join(d, pattern.format(label=label, group=G))
            if not os.path.isfile(stem + ".log"):
                continue
            com, euler = parse_relion_align_log(stem + ".log")
            starts[G][var] = frame_from_relion(com, euler, vol_shape)
            if os.path.isfile(stem + ".mrc"):
                maps[G][var] = load_mrc(stem + ".mrc")
            sources.append(dict(group=G, variant=var, log=os.path.abspath(stem + ".log"),
                                com_x=com[0], com_y=com[1], com_z=com[2],
                                rot=euler[0], tilt=euler[1], psi=euler[2]))
        if not starts[G]:
            raise click.UsageError(f"{label} {G}: no relion_align_symmetry log "
                                   f"'{pattern.format(label=label, group=G)}.log' in any --aligned directory")
    return starts, maps, sources


@symmetry.command(name="scan")
@click.option('--volume', 'volumes', type=click.Path(exists=True, dir_okay=False), multiple=True, required=True,
              help="Unsymmetrised map (MRC) to test; repeat for several maps (controls included)")
@click.option('--half1', 'half1s', type=str, multiple=True,
              help="Half map 1 for each --volume, in the same order ('-' for none); used by test B's "
                   "half-map cross-profile")
@click.option('--half2', 'half2s', type=str, multiple=True, help="Half map 2 for each --volume, as --half1")
@click.option('--label', 'labels', type=str, multiple=True,
              help="Name of each --volume, in the same order (default: derived from the paths). Also the "
                   "{label} in --aligned_pattern")
@click.option('--control', 'controls', type=str, multiple=True,
              help="Label of a control map (e.g. an asymmetric particle given the same treatment); repeat")
@click.option('--groups', type=str, required=True, help="Comma-separated point groups to test, e.g. 'D6,D7,D8,C7'")
@click.option('--frame_group', type=str, default=None,
              help="Score every group inside this group's frame (e.g. O, to test T, D4, D2, C4 as O's "
                   "subgroups), in the orientation(s) where it is a subgroup, keeping the best one for the "
                   "data and the null alike. Only this group's relion_align_symmetry outputs are read and "
                   "searched. Default: each group in its own frame")
@click.option('--aligned', 'aligned', type=str, multiple=True, required=True,
              help="NAME=DIR of relion_align_symmetry outputs (e.g. default=aligned_default); repeat for "
                   "several settings. The better frame after the local search is kept per group")
@click.option('--aligned_pattern', type=str, default="{label}_{group}", show_default=True,
              help="Stem of the relion_align_symmetry outputs in each --aligned DIR (<stem>.log, and "
                   "optionally <stem>.mrc for the frame check)")
@click.option('--min_align_cc', type=float, default=0.99, show_default=True,
              help="Minimum CC between a frame and Relion's aligned map (checked when <stem>.mrc exists)")
@click.option('--filter', 'filt', type=str, default="bp12-30", show_default=True,
              help="Gaussian filter: 'bpHIGH-LOW' band-pass or 'lpRES' low-pass, Angstrom")
@click.option('--target_apix', type=float, default=6.0, show_default=True,
              help="Pixel size of the working grid (Fourier crop), Angstrom")
@click.option('--mask_radius', type=float, required=True,
              help="Spherical mask: radius out to which it is 1, Angstrom (size it from the radial profile)")
@click.option('--mask_edge_width', type=float, default=None,
              help="Spherical mask: width of the soft edge beyond --mask_radius, Angstrom "
                   "[default: 0.2 x --mask_radius]")
@click.option('--mask_edge_shape', type=click.Choice(["cos", "linear"]), default="cos", show_default=True,
              help="Shape of the soft edge: raised cosine or linear")
@click.option('--search', type=click.Choice(["RT", "R", "T", "none"]), default="RT", show_default=True,
              help="Local search of each frame: rotation + translation (centre), rotation, translation, none. "
                   "Translation is needed for Dn / T / O / I, whose operators move points along the axis")
@click.option('--max_rot', type=float, default=6.0, show_default=True, help="Search: rotation cap, degrees")
@click.option('--max_shift', type=float, default=18.0, show_default=True, help="Search: translation cap, Angstrom")
@click.option('--axial_range', type=float, default=18.0, show_default=True,
              help="Search: range of the initial centre scan along the principal axis, +- Angstrom")
@click.option('--axial_step', type=float, default=1.5, show_default=True,
              help="Search: step of the centre scan, Angstrom")
@click.option('--null', 'null', type=click.Choice(["matched", "unrefined"]), default="matched", show_default=True,
              help="Null frames get the same search as the observed frame (matched; converged frames are "
                   "reported with and without), or no search (unrefined)")
@click.option('--nnull', type=int, default=200, show_default=True, help="Number of random null frames")
@click.option('--conv_deg', type=float, default=10.0, show_default=True,
              help="Matched null: null frames that end within this angle of the observed axis are 'converged'")
@click.option('--ns', type=str, default="2-12", show_default=True, help="Test B: orders n of S_n / Sp_n")
@click.option('--m_max', type=int, default=24, show_default=True, help="Test B: highest angular order")
@click.option('--profile_step', type=float, default=2.0, show_default=True, help="Test B: profile step, degrees")
@click.option('--index', type=int, default=None,
              help="Scan only the map at this 0-based position (e.g. a SLURM array task); run "
                   "`sifter symmetry summarize` afterwards")
@click.option('--procs', type=int, default=None,
              help="Processes for the null frames (default: SLURM_CPUS_PER_TASK, else 1)")
@click.option('--seed', type=int, default=0, show_default=True, help="Seed of the random null frames")
@click.option('--output', type=click.Path(file_okay=False), required=True, help="Output directory")
@click.pass_context
def scan(ctx, volumes, half1s, half2s, labels, controls, groups, frame_group, aligned, aligned_pattern,
         min_align_cc, filt, target_apix, mask_radius, mask_edge_width, mask_edge_shape, search, max_rot, max_shift, axial_range,
         axial_step, null, nnull, conv_deg, ns, m_max, profile_step, index, procs, seed, output):
    """
    Symmetry scan of unsymmetrised maps (seeds, cluster maps, C1 refinements).

    For every map and group, frames from relion_align_symmetry (read from
    --aligned) are converted to sifter's convention, checked against Relion's
    aligned map, and refined locally (--search). Then:

    Test A: per-element scores CC(x, g.x) by class and over the group,
    against random-axis null frames. Says whether the map is symmetric under
    the group's operators about this frame; it does not pick n for rings.

    Test B: harmonic shares S_n of the axial profile and Sp_n of the
    perpendicular 2-fold profile about the principal axis, against the same
    null frames. This is what picks n.

    With --frame_group F, only F's frames are read and searched, and every
    group is scored inside F's frame (e.g. T, D4, D2, C4 inside O), in the
    best of the orientations where it is a subgroup of F.

    Per map, <output>/<label>/ holds frames.tsv, scores.tsv (long format),
    elements.tsv (every operator's score against its null), axes.tsv (every
    axis's score, and the ranked-axis test of how many axes of each class are
    present), null_samples.tsv.gz, profiles_<group>.npz and <label>_<group>_frame.npz
    (<group>_in_<F> with --frame_group).
    The frame files are sifter transforms: `sifter register apply --transform`
    resamples a map (or rotates particles) into the symmetry frame. Without
    --index, `summarize` runs at the end.
    """
    import numpy as np
    import pandas as pd
    from sifter.dataio.mrc import load_mrc, get_voxel_size
    from sifter.routines.register import _make_labels
    from sifter.volume.align import save_transform
    from sifter.volume.symmetry import scan_map, parse_group

    group_list = _parse_list(groups)
    if frame_group:
        frame_group = frame_group.strip().upper()
        group_list = [frame_group] + [G for G in group_list if G.strip().upper() != frame_group]
    for G in group_list:
        try:
            if parse_group(G) == ("C", 1):
                raise click.BadParameter("C1 has no operators to test")
        except ValueError as e:
            raise click.BadParameter(str(e))
    ns_t = _parse_ns(ns)
    aligned_dirs = _parse_aligned(aligned)
    names = _make_labels(list(volumes), labels)
    h1 = _optional_paths(half1s, len(volumes), "--half1")
    h2 = _optional_paths(half2s, len(volumes), "--half2")
    for i, (a, b) in enumerate(zip(h1, h2)):
        if (a is None) != (b is None):
            raise click.BadParameter(f"{names[i]}: give both half maps or neither")
    unknown = set(controls) - set(names)
    if unknown:
        raise click.BadParameter(f"--control labels not among the maps: {sorted(unknown)}")
    if mask_radius <= 0 or (mask_edge_width is not None and mask_edge_width <= 0):
        raise click.BadParameter("--mask_radius and --mask_edge_width must be positive")
    if procs is None:
        procs = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    todo = range(len(volumes))
    if index is not None:
        if not 0 <= index < len(volumes):
            raise click.BadParameter(f"--index {index} out of range for {len(volumes)} volumes")
        todo = [index]

    os.makedirs(output, exist_ok=True)
    if index in (None, 0):
        with open(os.path.join(output, "scan_symmetry.json"), 'w') as f:
            json.dump(dict(ctx.params, procs=procs), f, indent=4)

    for i in todo:
        label, path = names[i], volumes[i]
        od = os.path.join(output, label)
        os.makedirs(od, exist_ok=True)
        apix = float(get_voxel_size(path))
        vols = {"merged": load_mrc(path)}
        if h1[i]:
            vols["half1"], vols["half2"] = load_mrc(h1[i]), load_mrc(h2[i])
        frame_groups = [frame_group] if frame_group else group_list
        starts, amaps, sources = _relion_starts(vols["merged"].shape, label, frame_groups, aligned_dirs,
                                                aligned_pattern)
        scored = {frame_group: group_list} if frame_group else None
        click.echo(f"=== {label}: {path} (box {vols['merged'].shape[0]}, {apix} A"
                   f"{', half maps' if h1[i] else ''}{', control' if label in controls else ''})")
        try:
            res = scan_map(vols, apix, starts, groups=scored, mask_radius=mask_radius,
                           mask_edge_width=mask_edge_width, mask_edge_shape=mask_edge_shape, filt=filt, target_apix=target_apix, search=search, null=null,
                           nnull=nnull, seed=seed, procs=procs, conv_deg=conv_deg, max_rot=max_rot,
                           max_shift=max_shift, axial_range=axial_range, axial_step=axial_step, ns=ns_t,
                           m_max=m_max, profile_step=profile_step, aligned=amaps, min_align_cc=min_align_cc,
                           log=lambda s: click.echo(f"{label} {s}"))
        except ValueError as e:
            raise click.ClickException(f"{label}: {e}")

        tag = dict(map=label, role="control" if label in controls else "map")
        with open(os.path.join(od, "map.json"), 'w') as f:
            json.dump(dict(tag, volume=os.path.abspath(path), half1=h1[i], half2=h2[i], apix=apix,
                           apix_working=res["apix_working"]), f, indent=4)
        pd.DataFrame(sources).assign(**tag).to_csv(os.path.join(od, "relion_frames.tsv"), sep="\t",
                                                   index=False, float_format="%.6g")
        pd.DataFrame(res["frames"]).assign(**tag).to_csv(os.path.join(od, "frames.tsv"), sep="\t",
                                                         index=False, float_format="%.6g")
        pd.DataFrame(res["scores"]).assign(**tag).to_csv(os.path.join(od, "scores.tsv"), sep="\t",
                                                         index=False, float_format="%.6g")
        pd.DataFrame(res["elements"]).assign(**tag).to_csv(os.path.join(od, "elements.tsv"), sep="\t",
                                                           index=False, float_format="%.6g")
        pd.DataFrame(res["axes"]).assign(**tag).to_csv(os.path.join(od, "axes.tsv"), sep="\t",
                                                       index=False, float_format="%.6g")
        pd.DataFrame(res["nulls"]).assign(**tag).to_csv(os.path.join(od, "null_samples.tsv.gz"), sep="\t",
                                                        index=False, float_format="%.6g")
        for (F, G), prof in res["profiles"].items():
            flat = {"theta": prof["theta"], "phi": prof["phi"]}
            for kind in ("m", "h"):
                for k, v in prof.get(kind, {}).items():
                    flat[f"{kind}_{k}"] = v
            np.savez(os.path.join(od, f"profiles_{_frame_name(G, F)}.npz"), **flat)
        for (F, G), ch in res["chosen"].items():
            save_transform(os.path.join(od, f"{label}_{_frame_name(G, F)}_frame.npz"), ch["R"], ch["t"],
                           apix=apix, shape=vols["merged"].shape, group=G, frame_group=F,
                           variant=ch["variant"], embedding=ch["embedding"], score=ch["score"],
                           source=os.path.abspath(path))
        click.echo(f"=== {label}: done")

    if index is None:
        ctx.invoke(summarize, output=output, axis_group=None)


def _frame_name(group, frame_group):
    return group if group == frame_group else f"{group}_in_{frame_group}"


def _generator_verdicts(a):
    """Per map and scored group: the weakest generator class (lowest z), its z and p."""
    import numpy as np
    import pandas as pd
    from sifter.volume.symmetry import generator_classes

    rows = []
    for (role, mp, scored, G), d in a.groupby(["role", "map", "scored", "group"]):
        gens = generator_classes(G)
        d = d.set_index("stat")
        cls = [f"class:{c}" for c in gens if f"class:{c}" in d.index]
        if not cls:
            continue
        z = d.loc[cls, "z"].astype(float)
        weakest = z.idxmin() if z.notna().any() else cls[0]
        rows.append(dict(role=role, map=mp, scored=scored, group=G, generators=",".join(gens),
                         weakest=weakest[6:], min_z=float(z.min()) if z.notna().any() else np.nan,
                         max_p=float(d.loc[cls, "p"].max()), score_weakest=float(d.loc[weakest, "score"])))
    return pd.DataFrame(rows)


def _axes_present(axes, alpha):
    """Per map, scored group and class: axes present by the ranked-axis test, and the z of every rank."""
    import pandas as pd
    from sifter.volume.symmetry import axes_present

    if axes.empty:
        return pd.DataFrame()
    h = _headline_subset(axes[axes["kind"] == "rank"]).copy()
    h["scored"] = [_frame_name(g, f) for g, f in zip(h["group"], h["frame_group"])]
    rows = []
    for (role, mp, scored, cls), d in h.groupby(["role", "map", "scored", "cls"]):
        d = d.sort_values("rank")
        rows.append(dict(role=role, map=mp, scored=scored, cls=cls, n_axes=int(d["n_axes"].iloc[0]),
                         present=axes_present(d.to_dict("records"), alpha),
                         z_weakest=float(d["z"].iloc[0]), p_weakest=float(d["p"].iloc[0]),
                         z_by_rank=",".join(f"{z:+.1f}" for z in d["z"])))
    return pd.DataFrame(rows)


def _headline_subset(scores):
    """The reading recommended per null: matched -> converged frames excluded; unrefined -> all."""
    sel = scores["frame"] == "searched"
    matched = scores["null"] == "matched"
    return scores[sel & ((matched & (scores["subset"] == "excl")) | (~matched & (scores["subset"] == "all")))]


@symmetry.command(name="summarize")
@click.option('--output', type=click.Path(exists=True, file_okay=False), required=True,
              help="Output directory of `sifter symmetry scan`")
@click.option('--axis_group', type=str, default=None,
              help="Group whose frame's axis is used for the printed test-B table (default: all groups)")
@click.option('--axes_p', type=float, default=0.01, show_default=True,
              help="p threshold of the ranked-axis test that counts the axes present per class")
def summarize(output, axis_group, axes_p):
    """
    Merge the per-map results of `sifter symmetry scan` into scores.tsv,
    elements.tsv and frames.tsv, and write wide tables:

    summary_generators.tsv: per group, the weakest of its generator classes
    (e.g. O: the +-90 deg 4-folds and the 3-folds; Dn: Cn_z and C2_perp),
    its z and p. A group is supported only if all its generators beat the
    null. Use this, not the group score, to compare a group with its
    subgroups: a subgroup always fits at least as well.

    summary_axes.tsv: per class, how many of its axes are present (ranked-axis
    test: the k-th weakest axis against the null's k-th weakest, p <= --axes_p),
    with the z of every rank. E.g. 3/3 for O's 4-folds means that even the
    weakest 4-fold axis beats the null's weakest.

    summary_A.tsv: test A group and class scores with z; summary_B.tsv: test B,
    z of S_n / Sp_n by n.

    The wide tables use the searched frame against the matched null without
    converged null frames (or against the unrefined null); the merged long
    tables have every row.
    """
    import glob
    import pandas as pd

    dirs = sorted(d for d in glob.glob(os.path.join(output, "*")) if os.path.isfile(os.path.join(d, "scores.tsv")))
    if not dirs:
        raise click.UsageError(f"no per-map results under {output}")
    scores = pd.concat([pd.read_csv(os.path.join(d, "scores.tsv"), sep="\t") for d in dirs], ignore_index=True)
    frames = pd.concat([pd.read_csv(os.path.join(d, "frames.tsv"), sep="\t") for d in dirs], ignore_index=True)
    elements = pd.concat([pd.read_csv(os.path.join(d, "elements.tsv"), sep="\t") for d in dirs
                          if os.path.isfile(os.path.join(d, "elements.tsv"))], ignore_index=True)
    elements.to_csv(os.path.join(output, "elements.tsv"), sep="\t", index=False, float_format="%.6g")
    axes = pd.concat([pd.read_csv(os.path.join(d, "axes.tsv"), sep="\t") for d in dirs
                      if os.path.isfile(os.path.join(d, "axes.tsv"))], ignore_index=True)
    axes.to_csv(os.path.join(output, "axes.tsv"), sep="\t", index=False, float_format="%.6g")
    scores.to_csv(os.path.join(output, "scores.tsv"), sep="\t", index=False, float_format="%.6g")
    frames.to_csv(os.path.join(output, "frames.tsv"), sep="\t", index=False, float_format="%.6g")

    h = _headline_subset(scores).copy()
    h["scored"] = [_frame_name(g, f) for g, f in zip(h["group"], h["frame_group"])]
    a = h[h["test"] == "A"].copy()
    a["cell"] = a.apply(lambda r: f"{r.score:.3f} {r.z:+.1f}", axis=1)
    wa = a.pivot_table(index=["role", "map"], columns=["stat", "scored"], values="cell", aggfunc="first")
    wa.to_csv(os.path.join(output, "summary_A.tsv"), sep="\t")
    b = h[h["test"] == "B"].copy()
    b["n"] = b["n"].astype(int)
    wb = b.pivot_table(index=["role", "map", "scored", "kind"], columns=["stat", "n"], values="z", aggfunc="first")
    wb.to_csv(os.path.join(output, "summary_B.tsv"), sep="\t", float_format="%.2f")

    present = _axes_present(axes, axes_p)
    present.to_csv(os.path.join(output, "summary_axes.tsv"), sep="\t", index=False, float_format="%.6g")
    gen = _generator_verdicts(a)
    if len(present) and len(gen):
        lookup = {(r.map, r.scored, r.cls): f"{r.present}/{r.n_axes}" for r in present.itertuples()}
        gen["axes_present"] = [
            "; ".join(f"{c} {lookup.get((r.map, r.scored, c), '?')}" for c in r.generators.split(","))
            for r in gen.itertuples()]
    gen.to_csv(os.path.join(output, "summary_generators.tsv"), sep="\t", index=False, float_format="%.6g")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 80)
    gen["cell"] = gen.apply(lambda r: f"{r.min_z:+.1f} ({r.weakest})", axis=1)
    click.echo("\nGenerators: z of the weakest generator class against the null (all must be present)\n"
               + gen.pivot_table(index=["role", "map"], columns="scored", values="cell", aggfunc="first").to_string())
    if len(present):
        present["cell"] = present.apply(
            lambda r: f"{r.present}/{r.n_axes} ({r.z_weakest:+.1f})" if r.n_axes > 1 else f"{r.present}/1", axis=1)
        click.echo(f"\nAxes present per class (ranked-axis test, p <= {axes_p}; z of the weakest axis against "
                   f"the null's weakest)\n"
                   + present.pivot_table(index=["role", "map"], columns=["scored", "cls"], values="cell",
                                         aggfunc="first").to_string())
        nmin = int(axes["n_null"].min()) if "n_null" in axes else 0
        if nmin and 1.0 / (nmin + 1) > axes_p:
            click.echo(f"note: with {nmin} null frames p cannot fall below {1.0 / (nmin + 1):.3f} > --axes_p "
                       f"{axes_p}, so no axis can count as present", err=True)
    c = a[a["stat"].str.startswith("class:")].copy()
    c["cls"] = c["stat"].str[6:]
    click.echo("\nTest A, searched frames: z of each element class against the null\n"
               + c.pivot_table(index=["role", "map"], columns=["scored", "cls"], values="z",
                               aggfunc="first").round(1).to_string())
    bm = b[(b["kind"] == "m") & (b["stat"] == "S")]
    if axis_group:
        bm = bm[bm["group"].str.upper() == axis_group.strip().upper()]
    rows = []
    for (role, mp, G), d in bm.groupby(["role", "map", "scored"]):
        d = d.sort_values("z", ascending=False)
        rows.append(dict(role=role, map=mp, axis_from=G,
                         top=f"{d.n.iloc[0]}:{d.z.iloc[0]:+.1f}",
                         next=f"{d.n.iloc[1]}:{d.z.iloc[1]:+.1f}" if len(d) > 1 else ""))
    if rows:
        click.echo("\nTest B, merged map: n with the highest z of S_n, and the runner-up\n"
                   + pd.DataFrame(rows).set_index(["role", "map", "axis_from"]).to_string())
    click.echo(f"\nwrote {output}/scores.tsv, elements.tsv, axes.tsv, frames.tsv, summary_generators.tsv, "
               f"summary_axes.tsv, summary_A.tsv, summary_B.tsv")


command = symmetry
