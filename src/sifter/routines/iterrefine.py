import glob
from pathlib import Path
import rich_click as click

@click.group()
def iterrefine():
    """CLI routines related to iterative template-based refinement."""
    pass

@iterrefine.command(name="display")
@click.option('--refine_stars', type=str, help="Glob path to iterative refinement runs")
@click.option('--x', type=int, help="X dimensions of the tilt-series")
@click.option('--y', type=int, help="Y dimensions of the tilt-series")
@click.option('--z', type=int, help="Number of depth pixels tomograms were reconstructed with")
@click.option('--pixel_size', type=float, help="Pixel size of tilt-series in Angstrom")
@click.option('--diameter', type=float, help="Particles within this distance to the tomogram edge will be removed")
@click.option('--config', type=str, help="Copick configuration file")
@click.option('--extract_shape', type=int, nargs=3, help="X,Y,Z extraction shape in Angstrom")
@click.option('--tomo_type', type=str, help="Tomogram type")
@click.option('--voxel_spacing', type=float, help="Tomogram voxel size in Angstrom")
@click.option('--n_workers', type=int, default=4, help="Number of workers to parallelize extraction over")
@click.option('--strip_prefix', type=str, default=None,
              help="Prefix to remove from run names in the starfiles so they match the copick run names "
                   "(inferred if not given and the names do not match)")
@click.pass_context
def display(ctx, refine_stars: list, x: int, y: int, z: int, pixel_size: float, diameter: float,
            config: str, extract_shape: tuple, tomo_type: str, voxel_spacing: float, n_workers=int,
            strip_prefix: str = None):
    """
    Display the results of a 2D classification run: both the classes and the
    constituent particles of the selected class(es). Support interactive export
    of selected classes to a copick project. The final classification iteration
    from class_dir is loaded.
    """

    from sifter.display.base_refine3d import IterativeRefine3D
    from sifter.display.app_refine3d import build_app
    print(ctx.params)

    ir3d = IterativeRefine3D(
        glob.glob(refine_stars), x, y, z, pixel_size, diameter,
        config, extract_shape, tomo_type, voxel_spacing, n_workers,
        strip_prefix=strip_prefix,
    )
    build_app(ir3d).launch(share=True)
    
command = iterrefine
