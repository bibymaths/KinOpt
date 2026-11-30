"""Command-line shortcuts for KinOpt (Typer).

Run as ``python -m config.cli <command>`` from the repository root:

- ``kinopt``: run the local optimization, ``python -m kinopt.local``, passing every further option through
  (for example ``--method scipy-slsqp`` or ``--copy_to_ode_data_dir``; see ``python -m kinopt.local --help``).
  ``kinopt.local`` reads ``config.toml`` itself.
- ``clean``: delete caches and build artifacts in the repository, leaving ``.git``, ``.pixi`` and virtual
  environments untouched.
"""
import shutil
from pathlib import Path
import subprocess as sp
import sys
import typer

ROOT = Path(__file__).resolve().parent.parent
# Interpreter of the active environment, so subprocesses use the same packages.
PY = sys.executable
# Folders that `clean` never enters: version control and installed environments.
PROTECTED_DIRS = {".git", ".pixi", ".venv", "venv", "env", "node_modules"}


def _run(cmd: list[str]) -> None:
    """Print a command and run it as `python -m <cmd>` from the repository root.

    Args:
        cmd: Module name followed by its arguments.

    Raises:
        subprocess.CalledProcessError: The command exits with a non-zero status.
    """
    typer.echo(f"$ {' '.join(cmd)}")
    sp.check_call([PY, "-m", *cmd], cwd=ROOT)


app = typer.Typer(help="CLI shortcuts for the KinOpt workflow")


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def kinopt(ctx: typer.Context):
    """Run the local kinase-weight fit (`python -m kinopt.local`), passing all further options through.

    Args:
        ctx: Typer context; its extra arguments are passed to `kinopt.local` unchanged.
    """
    _run(["kinopt.local", *ctx.args])


def _cleanable(root: Path, patterns: list[str]):
    """Yield the paths under `root` that match `patterns`, without entering protected folders.

    Args:
        root: Folder to search.
        patterns: Glob patterns matched against file and folder names.

    Yields:
        Path: Each matching file or folder (a matching folder is not searched further).
    """
    for entry in root.iterdir():
        if entry.is_dir() and entry.name in PROTECTED_DIRS:
            continue
        if any(entry.match(p) for p in patterns):
            yield entry
        elif entry.is_dir() and not entry.is_symlink():
            yield from _cleanable(entry, patterns)


@app.command()
def clean():
    """Delete caches and build artifacts in the repository.

    Removes `__pycache__`, `*.pyc`, `*.pyo`, `*.nbc` (Numba cache), `.pytest_cache`, `.mypy_cache`, `build`,
    `dist` and `*.egg-info`, but never enters `.git`, `.pixi`, `.venv`, `venv`, `env` or `node_modules`.
    Prints how many entries were deleted; errors on single paths are printed and skipped.
    """
    patterns = ["__pycache__", "*.pyc", "*.pyo", "*.nbc", ".pytest_cache", ".mypy_cache", "build", "dist",
                "*.egg-info"]
    count = 0
    for path in list(_cleanable(ROOT, patterns)):
        try:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
            count += 1
        except Exception as e:
            typer.echo(f"Error deleting {path}: {e}")
    typer.echo(f"Cleaned up {count} cached files and directories.")


if __name__ == "__main__":
    app()
