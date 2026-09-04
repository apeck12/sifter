import os
import json
import rich_click as click
import sifter.minislab.stack as stack
from sifter.dataio.mrc import save_mrc
from sifter.dataio.copicker import convert_copick_entry
from sifter.dataio.relion import make_particles_starfile
from copick.impl.filesystem import CopickRootFSSpec


@click.group()
def minislabs():
    """CLI routines related to minislabs (per-particle projections)."""
    pass


@minislabs.command(name="generate")
@click.option('--config', type=str, help="Copick configuration file")
@click.option('--extract_shape', type=int, nargs=3, help="X,Y,Z extraction shape in Angstrom")
@click.option('--particle', type=str, help="Particle name")
@click.option('--user_id', type=str, help="Copick user ID")
@click.option('--session_id', type=str, help="Copick session ID")
@click.option('--tomo_type', type=str, help="Tomogram type")
@click.option('--voxel_spacing', type=float, help="Tomogram voxel size in Angstrom")
@click.option('--output', type=str, help="Output directory")
@click.option('--invert_contrast/--dont_invert_contrast', type=bool, default=True, help="Invert contrast for Relion-5 processing")
@click.option('--normalize/--dont_normalize', type=bool, default=True, help="Normalize for Relion-5 processing")
@click.option('--run_names', type=str, multiple=True, default=[], help="Tomogram run name(s) to process")
@click.option('--n_workers', type=int, default=4, help="Number of workers to parallelize extraction over")
@click.pass_context
def generate(ctx, config: str, extract_shape: tuple, particle: str, user_id: str, session_id: str, tomo_type: str,
             voxel_spacing: float, output: str, invert_contrast: bool, normalize: bool, run_names: list, n_workers=int):        
    """
    Generate a particle stack and starfile as input for Relion 2D classification.
    Particle coordinates are retrieved from the input copick project and the stack
    is built from projecting extracted subvolumes around each particle center along
    the z-axis. Outputs a particle stack in mrcs format and corresponding starfile.
    """

    # generate output directory and parameter settings file
    os.makedirs(output, exist_ok=True)
    with open(os.path.join(output, "make_minislabs.json"), 'w') as f:
        json.dump(ctx.params, f, indent=4)

    # generate particle stack
    root = CopickRootFSSpec.from_file(config)
    particles = convert_copick_entry(root, user_id, session_id, [particle], run_names=run_names)
    if particles.empty:
        raise ValueError("No particles found under given particle, user_id, and session_id")       
    tomo_projs = stack.generate(particles, config, extract_shape, tomo_type, voxel_spacing, n_workers=n_workers)
    if invert_contrast:
        tomo_projs *= -1
    if normalize:
        tomo_projs = stack.normalize(tomo_projs)
        
    # write output stack and starfile
    out_stack = os.path.join(output, "particles.mrcs")
    save_mrc(out_stack, tomo_projs, apix=voxel_spacing)
    make_particles_starfile(out_stack, tomo_projs.shape, voxel_spacing)
    particles.to_csv(os.path.join(output, "particles.csv"), index=False)


@minislabs.command(name="display")
@click.option('--class_dir', type=str, help="Path to Relion 2D classification results")
@click.option('--particle_stack', type=str, help="Path to input particle stack used for classification")
@click.option('--particle_coords', type=str, help="Path to csv file specifying the coordinates corresponding to stack")
@click.option('--config', type=str, help="Copick configuration file")
@click.option('--template', 'templates', type=str, multiple=True, default=(),
              help="Reference volume to compare against class averages. Format: PATH, or LABEL=PATH to assign a custom label")
@click.option('--nrot', type=int, default=1000, help="Number of random rotations sampled for projection matching")
@click.option('--max_shift', type=int, default=1, help="Max pixel shift searched during cross-correlation matching")
@click.pass_context
def display(ctx, class_dir: str, particle_stack: str, particle_coords: str = None,
            config: str = None, templates: tuple = (), nrot: int = 1000, max_shift: int = 1):
    """
    Display the results of 2D classification run, both classes and constituent
    particles of the currently selected class. Optionally compare to reference 
    volumes. Export particles from selected classes to a copick project. 
    """

    from sifter.display.base_class2d import Classification2D
    from sifter.display.app_class2d import build_app

    def _parse_template_arg(raw: str):
        if "=" in raw:
            label, path = raw.split("=", 1)
            label = label.strip() or None
            path = path.strip()
        else:
            label, path = None, raw.strip()
        return path, label

    parsed_templates = [_parse_template_arg(t) for t in templates]

    c2d = Classification2D(class_dir, particle_stack, particle_coords, config)
    build_app(
        c2d,
        initial_templates=parsed_templates,
        initial_nrot=nrot,
        initial_max_shift=max_shift,
    ).launch(share=True)

    
command = minislabs
