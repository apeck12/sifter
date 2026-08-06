import importlib
import pkgutil
import click
from sifter import routines

@click.group()
def cli():
    """sifter: a collection of CLI routines."""
    pass

def _register_routines():
    for _, name, _ in pkgutil.iter_modules(routines.__path__):
        module = importlib.import_module(f"sifter.routines.{name}")
        command = getattr(module, "command", None)
        if isinstance(command, click.BaseCommand):
            cli.add_command(command)

_register_routines()

def main():
    cli()
    
if __name__ == "__main__":
    main()
