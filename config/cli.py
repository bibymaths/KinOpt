"""Command-line entry point for KinOpt.

A Typer wrapper that runs KinOpt stages as `python -m <module>` from the repository root, using the current
Python interpreter.

Known limitations of the current commands:

- `kinopt` offers the modes `local | evol`, but only `kinopt.local` exists; `--mode evol` fails because
  there is no `kinopt.evol` module.
- When `--conf` is given, `kinopt` passes `--conf <path>` to the module, but `kinopt.local` does not accept a
  `--conf` argument, so the call fails. Without `--conf`, `kinopt.local` reads `config.toml` itself.
- `all` calls `prep()`, which is not defined in this module, so it raises `NameError` before optimization starts.
"""
import shutil
from pathlib import Path
import subprocess as sp
import sys
import typer

ROOT = Path(__file__).resolve().parent.parent
# Interpreter of the active environment, so subprocesses use the same packages.
PY = sys.executable

def _run(cmd: list[str]) -> None:
    """Print a command and run it as `python -m <cmd>` from the repository root.

    Args:
        cmd: Module name followed by its arguments.

    Raises:
        subprocess.CalledProcessError: The command exits with a non-zero status.
    """
    typer.echo(f"$ {' '.join(cmd)}")
    sp.check_call([PY, "-m", *cmd], cwd=ROOT)


def _python_module(module: str, cfg: Path | None) -> list[str]:
    """Build the argument list `[module, "--conf", cfg]` for `_run`.

    Args:
        module: Python module to run.
        cfg: Path to the configuration file. If None, `--conf` is left out.

    Returns:
        The module name, followed by `--conf <cfg>` when a path is given.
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
    """Run kinase-phosphorylation optimization as `python -m kinopt.<mode>`.

    Only `local` works at present; see the module docstring for the limits of `mode` and `conf`.

    Args:
        mode: Optimization module to run: `local` (`kinopt.local`) or `evol` (module not present).
        conf: Configuration file passed on as `--conf`. If None, the module reads `config.toml`.
    """
    module = f"kinopt.{mode}"
    _run(_python_module(module, conf))

@app.command()
def clean():
    """Delete caches and build artifacts under the repository root.

    Removes, recursively, `__pycache__`, `*.pyc`, `*.pyo`, `*.nbc` (Numba cache), `.pytest_cache`,
    `.mypy_cache`, `build`, `dist` and `*.egg-info`, then prints how many entries were deleted. Errors on
    single paths are printed and skipped.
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
    for pattern in patterns:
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
    """Run preprocessing, then kinase optimization.

    Calls `prep()` and then the `kinopt` command. `prep` is not defined in this module, so this command
    currently raises `NameError`.

    Args:
        kin_mode: Mode passed to `kinopt`: `local` or `evol`.
        kin_conf: Configuration file passed to `kinopt`. If None, defaults from `config.toml` are used.
    """
    prep()
    kinopt.callback(mode=kin_mode, conf=kin_conf)

if __name__ == "__main__":
    app()
