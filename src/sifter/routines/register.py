import os
import json
import rich_click as click


@click.group()
def register():
    """CLI routines for registering volumes (and their particles) to a reference frame."""
    pass


def _parse_schedule(text: str) -> list:
    """Parse a comma-separated low-pass ladder; 'full', 'none' or a negative value means full resolution."""
    rungs = []
    for tok in text.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        if tok in ("full", "none"):
            rungs.append(None)
            continue
        val = float(tok)
        rungs.append(None if val < 0 else val)
    if not rungs:
        raise click.BadParameter(f"empty schedule '{text}'")
    return rungs


def _make_labels(paths: list, labels: tuple) -> list:
    """
    Output labels for a list of input files. Explicit labels are used if given;
    otherwise the file stem, or, if stems collide (e.g. several Relion
    run_class001.mrc), the path relative to the inputs' common directory.
    """
    if labels:
        if len(labels) != len(paths):
            raise click.BadParameter(f"got {len(labels)} labels for {len(paths)} files")
        out = list(labels)
    else:
        stems = [os.path.splitext(os.path.basename(p))[0] for p in paths]
        if len(set(stems)) == len(stems):
            out = stems
        else:
            absolute = [os.path.abspath(p) for p in paths]
            common = os.path.commonpath([os.path.dirname(p) for p in absolute])
            out = [os.path.splitext(os.path.relpath(p, common))[0].replace(os.sep, "_")
                   for p in absolute]
    if len(set(out)) != len(out):
        raise click.BadParameter(f"output labels are not unique: {out}")
    return out


def _resolve_device(device: str) -> str:
    import torch
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise click.UsageError("--device cuda requested but CUDA is not available")
    return device


def _check_volume(vol, path, shape, apix, apix_path, upsample, tol=1e-3):
    """Volumes must share the reference's box and pixel size; upsampling needs a cubic box."""
    if shape is not None and tuple(vol.shape) != tuple(shape):
        raise click.UsageError(f"{path}: shape {vol.shape} does not match {tuple(shape)}")
    if apix is not None and abs(apix_path - apix) > tol:
        raise click.UsageError(f"{path}: pixel size {apix_path} A does not match {apix} A")
    if upsample > 1 and len(set(vol.shape)) != 1:
        raise click.UsageError(f"{path}: --upsample > 1 requires a cubic box, got {vol.shape}")


def _write_rotated_starfile(in_path, out_path, R):
    import starfile
    from sifter.volume.align import rotate_particles

    star = starfile.read(in_path, always_dict=True)
    if "particles" not in star:
        raise click.UsageError(f"{in_path}: no data_particles block")
    star["particles"] = rotate_particles(star["particles"], R)
    starfile.write(star, out_path, overwrite=True)


@register.command(name="volumes")
@click.option('--reference', type=click.Path(exists=True, dir_okay=False), required=True,
              help="Reference map (MRC) defining the target frame")
@click.option('--volume', 'volumes', type=click.Path(exists=True, dir_okay=False), multiple=True, required=True,
              help="Map (MRC) to register to the reference; repeat for several maps")
@click.option('--output', type=click.Path(file_okay=False), required=True, help="Output directory")
@click.option('--starfile', 'starfiles', type=click.Path(exists=True, dir_okay=False), multiple=True,
              help="Particle starfile for each --volume, in the same order; written out with "
                   "orientations rotated into the reference frame")
@click.option('--label', 'labels', type=str, multiple=True,
              help="Output name for each --volume, in the same order (default: derived from the paths)")
@click.option('--sym_ops', type=str, default=None,
              help="Point group of the particle (e.g. C7, D7). For Cn/Dn the roll about the symmetry "
                   "axis is refined explicitly. Default: C1")
@click.option('--n_coarse', type=int, default=4000, show_default=True,
              help="Orientations sampled in the global search at the first rung of --schedule")
@click.option('--top_k', type=int, default=8, show_default=True,
              help="Candidates carried from the global search into refinement")
@click.option('--order', type=int, default=3, show_default=True,
              help="Spline order for the single final resampling")
@click.option('--upsample', type=int, default=2, show_default=True,
              help="Fourier upsampling factor for the final resampling (1 to disable)")
@click.option('--schedule', type=str, default="30,10,full", show_default=True,
              help="Round-1 low-pass ladder in Angstrom, coarse to fine; 'full' = full resolution")
@click.option('--round2/--no_round2', default=False, show_default=True,
              help="Run a second, local alignment round (optionally masked) on top of round 1. Maps are "
                   "still resampled once from the input, under the composed transform")
@click.option('--mask', type=click.Path(exists=True, dir_okay=False), default=None,
              help="Soft 0-1 mask in the reference frame for round 2 (default: whole box)")
@click.option('--init_transform', 'init_transforms', type=click.Path(exists=True, dir_okay=False),
              multiple=True,
              help="Round 2 only: existing transform (.npz) for each --volume, in the same order, to "
                   "start round 2 from instead of running round 1. Must map that same input --volume "
                   "(not an already-aligned map) into the reference frame; requires --round2")
@click.option('--round2_schedule', type=str, default="10,full", show_default=True,
              help="Round-2 low-pass ladder in Angstrom")
@click.option('--restarts', type=int, default=4, show_default=True,
              help="Round 2: extra starts perturbed about the round-1 solution")
@click.option('--perturb', type=float, default=2.0, show_default=True,
              help="Round 2: perturbation size for restarts, in degrees and voxels")
@click.option('--device', type=click.Choice(["auto", "cuda", "cpu"]), default="auto", show_default=True,
              help="Device for the search and refinement")
@click.option('--seed', type=int, default=0, show_default=True, help="Random seed")
@click.pass_context
def volumes(ctx, reference: str, volumes: tuple, output: str, starfiles: tuple, labels: tuple,
            sym_ops: str, n_coarse: int, top_k: int, order: int, upsample: int, schedule: str,
            round2: bool, mask: str, init_transforms: tuple, round2_schedule: str, restarts: int,
            perturb: float,
            device: str, seed: int):
    """
    Register one or more maps to a reference map. Each map is aligned by a global
    orientation search at low resolution followed by refinement down a resolution
    ladder, then resampled once into the reference frame. Writes, per map, the
    aligned map (<label>.mrc), the transform (<label>_transform.npz), and optionally
    the rotated particles (<label>.star). Use `sifter register apply` with the saved
    transform to bring half maps or postprocessed maps into the same frame.

    With --round2, a second, local (optionally masked) refinement of the total
    transform follows round 1; --init_transform skips round 1 and starts round 2
    from saved transforms. Either way the written map is a single resampling of
    the input --volume under the final transform.
    """
    import time
    import numpy as np
    from sifter.dataio.mrc import load_mrc, save_mrc, get_voxel_size
    import sifter.volume.align as align

    if starfiles and len(starfiles) != len(volumes):
        raise click.BadParameter(f"got {len(starfiles)} starfiles for {len(volumes)} volumes")
    if mask and not round2:
        raise click.UsageError("--mask is only used by round 2; add --round2")
    if init_transforms and not round2:
        raise click.UsageError("--init_transform starts round 2 from a saved transform; add --round2")
    if init_transforms and len(init_transforms) != len(volumes):
        raise click.BadParameter(f"got {len(init_transforms)} init transforms for {len(volumes)} volumes")
    names = _make_labels(list(volumes), labels)
    sched1 = _parse_schedule(schedule)
    sched2 = _parse_schedule(round2_schedule)
    sym_order = align.symmetry_axis_order(sym_ops)
    if sym_ops and sym_order is None and sym_ops.strip().upper() != "C1":
        click.echo(f"warning: --sym_ops {sym_ops}: the roll about a symmetry axis is only refined "
                   f"for Cn/Dn groups; {sym_ops} maps get the rigid registration only", err=True)
    device = _resolve_device(device)

    os.makedirs(output, exist_ok=True)
    params = dict(ctx.params, device=device)
    with open(os.path.join(output, "register_volumes.json"), 'w') as f:
        json.dump(params, f, indent=4)

    ref = load_mrc(reference)
    apix = float(get_voxel_size(reference))
    ref_mask = align.reference_mask(ref)
    mask_vol = None
    if round2 and mask:
        mask_vol = load_mrc(mask)
        _check_volume(mask_vol, mask, ref.shape, apix, float(get_voxel_size(mask)), 1)

    click.echo(f"reference {reference}: box {ref.shape}, apix {apix} A, sym {sym_ops or 'C1'}, "
               f"device {device}")
    click.echo(("round 1 skipped, starting from --init_transform" if init_transforms
                else f"round 1 schedule {sched1}") +
               (f"; round 2 schedule {sched2}, mask {mask or 'none'}" if round2 else ""))

    header = ["label", "score", "sym_self_cc", "roll", "cc_ref"]
    if round2:
        header += ["cc_mask_r1", "cc_mask", "dRot", "dTrans"]
    rows = []
    width = max(len(n) for n in names + ["label"])

    def _fmt(row):
        return "  ".join([f"{row[0]:<{width}}"] + [f"{v:>12}" if isinstance(v, str) else f"{v:12.4f}"
                                                   for v in row[1:]])

    click.echo(_fmt(header))

    for i, (path, name) in enumerate(zip(volumes, names)):
        t0 = time.time()
        raw = load_mrc(path)
        _check_volume(raw, path, ref.shape, apix, float(get_voxel_size(path)), upsample)

        if init_transforms:
            init = align.load_transform(init_transforms[i])
            if init["shape"] is not None and tuple(init["shape"]) != tuple(ref.shape):
                raise click.UsageError(f"{init_transforms[i]}: box {init['shape']} does not match "
                                       f"the reference {tuple(ref.shape)}")
            if init["apix"] is not None and abs(init["apix"] - apix) > 1e-3:
                raise click.UsageError(f"{init_transforms[i]}: pixel size {init['apix']} A does not "
                                       f"match the reference {apix} A")
            if init["source"] is not None and init["source"] != os.path.abspath(path):
                click.echo(f"warning: {init_transforms[i]} was determined from {init['source']}, "
                           f"not {os.path.abspath(path)}", err=True)
            out = {"score": float("nan"), "sym_self_cc": float("nan"), "roll": None}
            R1, t1 = np.asarray(init["R"], float), np.asarray(init["t"], float)
        else:
            out = align.align_volume_to_reference(
                raw, ref, apix, schedule=sched1, n_coarse=n_coarse, top_k=top_k,
                sym_order=sym_order, device=device, seed=seed, order=order,
                return_volume=False)
            R1, t1 = np.asarray(out["R"], float), np.asarray(out["t"], float)
        roll = out["roll"]["angle"] if out["roll"] else float("nan")
        R, t = R1, t1

        r2 = None
        if round2:
            r2 = align.refine_alignment_masked(
                raw, ref, apix, R1, t1, mask=mask_vol, schedule=sched2,
                restarts=restarts, perturb=perturb, device=device, seed=seed)
            R, t = r2["R"], r2["t"]

        aligned = align.apply_rigid_transform(raw, R, t, order=order, upsample=upsample)
        cc_ref = align.masked_zncc(aligned, ref, ref_mask)
        row = [name, out["score"], out["sym_self_cc"], roll, cc_ref]
        extra = {}
        if round2:
            w = mask_vol
            # round-1 map scored with the same mask, so the gain is comparable
            aligned_r1 = align.apply_rigid_transform(raw, R1, t1, order=order, upsample=upsample)
            cc_mask_r1 = align.masked_zncc(aligned_r1, ref, w)
            cc_mask = align.masked_zncc(aligned, ref, w)
            row += [cc_mask_r1, cc_mask, r2["dRot"], r2["dTrans"]]
            extra = dict(R_zyx_round1=R1, t_zyx_round1=t1, cc_mask=cc_mask,
                         cc_mask_round1=cc_mask_r1, round2_score=r2["score"],
                         init_transform=os.path.abspath(init_transforms[i]) if init_transforms else None)

        save_mrc(os.path.join(output, f"{name}.mrc"), aligned.astype(np.float32), apix=apix)
        align.save_transform(
            os.path.join(output, f"{name}_transform.npz"), R, t, apix=apix, shape=ref.shape,
            score=out["score"], sym_self_cc=out["sym_self_cc"], roll=roll, cc_ref=cc_ref,
            source=os.path.abspath(path), reference=os.path.abspath(reference), **extra)
        if starfiles:
            _write_rotated_starfile(starfiles[i], os.path.join(output, f"{name}.star"), R)

        rows.append(row)
        click.echo(_fmt(row) + f"   ({time.time() - t0:.0f} s)")

    with open(os.path.join(output, "summary.tsv"), 'w') as f:
        f.write("\t".join(header) + "\n")
        for row in rows:
            f.write("\t".join(v if isinstance(v, str) else f"{v:.6g}" for v in row) + "\n")


@register.command(name="apply")
@click.option('--transform', type=click.Path(exists=True, dir_okay=False), required=True,
              help="Transform (.npz) written by `sifter register volumes`")
@click.option('--volume', 'volumes', type=click.Path(exists=True, dir_okay=False), multiple=True,
              help="Map (MRC) to resample with the transform, e.g. half maps or a postprocessed map")
@click.option('--starfile', 'starfiles', type=click.Path(exists=True, dir_okay=False), multiple=True,
              help="Particle starfile whose orientations should be rotated with the transform")
@click.option('--output', type=click.Path(file_okay=False), required=True, help="Output directory")
@click.option('--prefix', type=str, default="", help="Prefix for output file names")
@click.option('--order', type=int, default=3, show_default=True,
              help="Spline order for the resampling")
@click.option('--upsample', type=int, default=2, show_default=True,
              help="Fourier upsampling factor for the resampling (1 to disable)")
def apply(transform: str, volumes: tuple, starfiles: tuple, output: str, prefix: str,
          order: int, upsample: int):
    """
    Apply a saved transform to further maps and/or starfiles, so that e.g. half maps
    and postprocessed maps share exactly the transform determined from the full map
    instead of being registered independently. Outputs are named <prefix><stem>.
    """
    import numpy as np
    from sifter.dataio.mrc import load_mrc, save_mrc, get_voxel_size
    import sifter.volume.align as align

    if not volumes and not starfiles:
        raise click.UsageError("nothing to do: give at least one --volume or --starfile")
    tr = align.load_transform(transform)
    os.makedirs(output, exist_ok=True)

    for path, name in zip(volumes, _make_labels(list(volumes), ()) if volumes else []):
        vol = load_mrc(path)
        apix = float(get_voxel_size(path))
        _check_volume(vol, path, tr["shape"], tr["apix"], apix, upsample)
        aligned = align.apply_rigid_transform(vol, tr["R"], tr["t"], order=order, upsample=upsample)
        out_path = os.path.join(output, f"{prefix}{name}.mrc")
        save_mrc(out_path, aligned.astype(np.float32), apix=apix)
        click.echo(f"wrote {out_path}")

    for path, name in zip(starfiles, _make_labels(list(starfiles), ()) if starfiles else []):
        out_path = os.path.join(output, f"{prefix}{name}.star")
        _write_rotated_starfile(path, out_path, tr["R"])
        click.echo(f"wrote {out_path}")


command = register
