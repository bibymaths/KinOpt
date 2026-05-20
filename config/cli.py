"""
Command‑line entry point for the phoskintime pipeline.
"""
import shutil
from pathlib import Path
import subprocess as sp
import sys
import typer

ROOT = Path(__file__).resolve().parent.parent
# current venv’s python
PY = sys.executable

def _run(cmd: list[str]) -> None:
    """
    Echo + run from the package root.
    Args:
        cmd: List of command line arguments.
    Returns:
        None
    """
    typer.echo(f"$ {' '.join(cmd)}")
    sp.check_call([PY, "-m", *cmd], cwd=ROOT)


def _python_module(module: str, cfg: Path | None) -> list[str]:
    """
    Return `python module [--conf path]`.

    Args:
        module: Python module to run.
        cfg: Path to the configuration file (optional).
    Returns:
        List of command line arguments.
    """
    cmd = [module]
    if cfg is not None:
        cmd += ["--conf", str(cfg)]
    return cmd


app = typer.Typer(help="CLI shortcuts for the KinOpt workflow")

@app.command()
def kinopt(
        mode: str = typer.Option("local", help="local | evol"),
        conf: Path | None = typer.Option(
            None, "--conf", file_okay=True, dir_okay=False, writable=False,
            help="Path to TOML/YAML config. Uses defaults if omitted."
        ),
):
    """
    Kinase-Phosphorylation Optimization.

    Args:
        mode: local | evol
        conf: Path to TOML/YAML config. Uses defaults if omitted.
    Returns:
        None
    """
    module = f"kinopt.{mode}"
    _run(_python_module(module, conf))

@app.command()
def clean():
    """
    Remove all __pycache__, .pyc, .nbc, and build artifacts recursively.
    """
    patterns = [
        "__pycache__",
        "*.pyc",
        "*.pyo",
        "*.nbc",  # Numba cache
        ".pytest_cache",
        ".mypy_cache",
        "build",  # setuptools build dir
        "dist",  # setuptools dist dir
        "*.egg-info"
    ]

    count = 0
    # Use ROOT from your existing cli.py
    for pattern in patterns:
        # rglob finds files recursively
        for path in ROOT.rglob(pattern):
            try:
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
                count += 1
                # typer.echo(f"Deleted: {path}") # Uncomment for verbose output
            except Exception as e:
                typer.echo(f"Error deleting {path}: {e}")

    typer.echo(f"Cleaned up {count} cached files and directories.")

@app.command()
def all(
        # propagate the same options to keep behaviour predictable
        kin_mode: str = typer.Option("local", help="kinopt mode: local | evol"),
        kin_conf: Path | None = typer.Option(None, help="kinopt config file"),
):
    """
    Run every stage in sequence.
    Preprocessing -> Kinase optimisation

    Args:
        kin_mode: kinopt mode: local | evol
        kin_conf: Path to TOML/YAML config. Uses defaults if omitted.
    Returns:
        None
    """
    prep()
    kinopt.callback(mode=kin_mode, conf=kin_conf)

if __name__ == "__main__":
    app()
