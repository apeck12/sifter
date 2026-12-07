import os
import glob
import json
import rich_click as click


@click.group()
def select():
    """CLI routines for selecting particles."""
    pass


def _expand_stars(patterns: tuple) -> list:
    """Expand each --refine_star value (a path or a quoted glob) into a sorted, de-duplicated list."""
    paths = []
    for pat in patterns:
        hits = sorted(glob.glob(pat)) if glob.has_magic(pat) else [pat]
        if not hits:
            raise click.BadParameter(f"no files match '{pat}'", param_hint="--refine_star")
        for h in hits:
            if not os.path.isfile(h):
                raise click.BadParameter(f"file not found: {h}", param_hint="--refine_star")
            if h not in paths:
                paths.append(h)
    if len(paths) < 2:
        raise click.BadParameter(f"need at least 2 refinement runs, got {len(paths)}",
                                 param_hint="--refine_star")
    return paths


@select.command(name="reliable")
@click.option('--refine_star', 'refine_stars', type=str, multiple=True, required=True,
              help="Final data starfile of a replicate refinement run; repeat for each run, or pass a "
                   "quoted glob. All runs are processed together")
@click.option('--particle', type=str, required=True, help="Particle name (copick pickable object)")
@click.option('--diameter', type=float, required=True,
              help="Particle diameter in Angstrom; particles within this distance of a tomogram edge are removed")
@click.option('--ctol', type=float, required=True,
              help="Coordinate discrepancy tolerance in Angstrom (mean pairwise across runs)")
@click.option('--rtol', type=float, required=True,
              help="Orientation discrepancy tolerance in degrees (mean pairwise across runs)")
@click.option('--sym_ops', type=str, default="C1", show_default=True,
              help="Point group of the particle, e.g. D7; orientation discrepancies are minimized over it")
@click.option('--xdim', type=int, required=True, help="X dimension of the tilt-series in pixels")
@click.option('--ydim', type=int, required=True, help="Y dimension of the tilt-series in pixels")
@click.option('--zdim', type=int, required=True, help="Number of depth pixels tomograms were reconstructed with")
@click.option('--pixel_size', type=float, required=True, help="Pixel size of the tilt-series in Angstrom")
@click.option('--config', type=click.Path(exists=True, dir_okay=False), required=True,
              help="Copick configuration file")
@click.option('--user_id', type=str, required=True, help="Copick user ID for the selected picks")
@click.option('--session_id', type=str, default=None,
              help="Copick session ID for the selected picks [default: c{ctol}r{rtol}]")
@click.option('--strip_prefix', type=str, default=None,
              help="Prefix to remove from run names in the starfiles (e.g. a session name) so they match "
                   "the copick run names")
@click.option('--skip_missing_runs', is_flag=True, default=False,
              help="Leave out of copick (with a warning) selected particles whose runs are not in the copick "
                   "project, instead of stopping")
@click.option('--omit_eulers', is_flag=True, default=False,
              help="Set orientations to zero in the copick picks (the CSV output keeps them)")
@click.option('--output', type=click.Path(file_okay=False), default=None,
              help="If given, also write the picks as CSV files and a diagnostic figure to this directory")
@click.option('--overwrite', is_flag=True, default=False,
              help="Replace existing copick picks with the same particle, user_id and session_id")
@click.pass_context
def reliable(ctx, refine_stars: tuple, particle: str, diameter: float, ctol: float, rtol: float,
             sym_ops: str, xdim: int, ydim: int, zdim: int, pixel_size: float, config: str,
             user_id: str, session_id: str, strip_prefix: str, skip_missing_runs: bool,
             omit_eulers: bool, output: str, overwrite: bool):
    """
    Select reliable particles from replicate 3D refinement runs: compute each
    particle's mean pairwise coordinate and orientation discrepancy across all the
    given runs, drop particles near the tomogram edges, keep those within --ctol and
    --rtol, and save them to a copick project (and optionally to CSV with a
    diagnostic figure). Nothing is written unless every run name matches a copick
    run and no picks would be silently overwritten.
    """
    from copick.impl.filesystem import CopickRootFSSpec
    from copick.util.escape import sanitize_name
    from sifter.approach.refine3d import process_replicates
    from sifter.particle.select import select_reliable_particles
    from sifter.particle.symmetry import sym_ops_from_group
    from sifter.dataio.copicker import (coords_to_copick, match_run_names, suggest_run_prefix,
                                        find_existing_picks)

    stars = _expand_stars(refine_stars)
    sym = None if sym_ops.strip().upper() == "C1" else sym_ops.strip()
    if sym is not None:
        try:
            sym_ops_from_group(sym)
        except ValueError as e:
            raise click.BadParameter(str(e), param_hint="--sym_ops")
    if session_id is None:
        session_id = f"c{ctol:g}r{rtol:g}"

    # copick replaces e.g. underscores with dashes; use and report the stored names
    names = {}
    for label, value in (("particle", particle), ("user_id", user_id), ("session_id", session_id)):
        names[label] = sanitize_name(value, suppress_warnings=True)
        if names[label] != value:
            click.echo(f"warning: copick stores {label} '{value}' as '{names[label]}'", err=True)

    root = CopickRootFSSpec.from_file(config)
    objects = [o.name for o in root.config.pickable_objects]
    if names["particle"] not in objects:
        raise click.BadParameter(f"'{particle}' is not a pickable object in {config}; available: {objects}",
                                 param_hint="--particle")
    existing = find_existing_picks(root, names["particle"], names["user_id"], names["session_id"])
    if existing and not overwrite:
        raise click.UsageError(
            f"copick already holds {particle} picks for user_id '{names['user_id']}', session_id "
            f"'{names['session_id']}' in {len(existing)} runs (e.g. {existing[0]}); use --overwrite "
            f"to replace them or choose another --session_id")

    click.echo(f"processing {len(stars)} refinement runs of {particle} (symmetry {sym_ops})")
    picks = process_replicates(stars, xdim, ydim, zdim, pixel_size, diameter, sym=sym)
    if picks.empty:
        raise click.UsageError("no particles left after matching across runs and removing edge particles")
    sel = select_reliable_particles(picks, ctol, rtol)
    click.echo(f"particles after edge removal: {len(picks)}; selected with ctol {ctol:g} A, "
               f"rtol {rtol:g} deg: {len(sel)} ({100 * len(sel) / len(picks):.1f}%)")

    # only runs that will receive picks must exist in copick; coords_to_copick would otherwise
    # silently create new runs
    copick_runs = [r.name for r in root.runs]
    mapping, unmatched = match_run_names(picks.run.values, copick_runs, strip_prefix)
    unmatched_sel = sorted(set(unmatched) & set(sel.run))
    if unmatched_sel:
        hint = suggest_run_prefix(unmatched_sel, copick_runs)
        if hint is not None:
            full = (strip_prefix or "") + hint
            raise click.UsageError(
                f"{len(unmatched_sel)} of {sel.run.nunique()} runs with selected particles do not match a "
                f"copick run (e.g. '{unmatched_sel[0]}' -> '{mapping[unmatched_sel[0]]}'); they look like "
                f"they need --strip_prefix '{full}'")
        n_drop = int(sel.run.isin(unmatched_sel).sum())
        listing = ", ".join(f"'{mapping[u]}'" for u in unmatched_sel)
        if not skip_missing_runs:
            raise click.UsageError(
                f"{n_drop} selected particles are in {len(unmatched_sel)} runs not in the copick project: "
                f"{listing}. Fix the run names (see --strip_prefix) or pass --skip_missing_runs to leave "
                f"them out of the copick picks")
        click.echo(f"warning: leaving {n_drop} selected particles out of copick: their runs are not in the "
                   f"project ({listing}); they are kept in the CSV output", err=True)
    elif unmatched:
        click.echo(f"note: {len(unmatched)} runs not in the copick project had no selected particles: "
                   + ", ".join(f"'{mapping[u]}'" for u in unmatched))

    if output is not None:
        from sifter.display.helpers import plot_reliability_hist2d

        os.makedirs(output, exist_ok=True)
        base = f"{particle}_{user_id}_{session_id}"
        with open(os.path.join(output, f"{base}.json"), 'w') as f:
            json.dump(dict(ctx.params, refine_stars=stars, n_picks=len(picks), n_selected=len(sel)),
                      f, indent=4)
        picks.to_csv(os.path.join(output, f"{base}_all.csv"), index=False)
        sel.to_csv(os.path.join(output, f"{base}.csv"), index=False)
        fig = plot_reliability_hist2d(picks, title=f"{particle}: {len(stars)} runs", ctol=ctol, rtol=rtol)
        fig.savefig(os.path.join(output, f"{base}.png"), dpi=300, bbox_inches='tight')
        click.echo(f"wrote {base}_all.csv, {base}.csv, {base}.png and {base}.json to {output}")

    out = sel[~sel.run.isin(unmatched_sel)].copy()
    out["run"] = out["run"].map(mapping)
    if omit_eulers:
        out.loc[:, ["rot", "tilt", "psi"]] = 0.0
    coords_to_copick(root, out, names["particle"], names["user_id"], names["session_id"],
                     overwrite=overwrite)
    # with --overwrite, runs that held picks from a previous selection but have none now are emptied
    stale = sorted(set(existing) - set(out["run"]))
    if stale:
        for run_name in stale:
            for picks_obj in root.get_run(run_name).get_picks(
                    object_name=names["particle"], user_id=names["user_id"], session_id=names["session_id"]):
                picks_obj.points = []
                picks_obj.store()
        click.echo(f"cleared stale picks in {len(stale)} runs with no selected particles")
    click.echo(f"saved {len(out)} picks in {out['run'].nunique()} runs to copick: particle "
               f"'{names['particle']}', user_id '{names['user_id']}', session_id '{names['session_id']}'"
               + (" (orientations set to zero)" if omit_eulers else ""))


command = select
