"""Command line: accepted methods match what the optimizer supports; --help reads nothing; config.cli works."""
import os
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

import config.cli as cli
from kinopt.local.config import constants
from kinopt.local.opt.methods import METHOD_ALIASES, METHODS
from kinopt.local.opt.optrun import run_optimization

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("method", list(METHODS) + list(METHOD_ALIASES))
def test_command_line_accepts_every_supported_method(monkeypatch, method):
    monkeypatch.setattr(sys, "argv", ["kinopt", "--method", method])
    assert constants.parse_args()[7] == method


@pytest.mark.parametrize("method", ["trust-constr", "cobyla", "nsga2"])
def test_command_line_rejects_other_methods(monkeypatch, method):
    monkeypatch.setattr(sys, "argv", ["kinopt", "--method", method])
    with pytest.raises(SystemExit):
        constants.parse_args()


def _eq(p):
    return p.sum() - 1.0


@pytest.mark.parametrize("method", list(METHODS) + list(METHOD_ALIASES))
def test_every_accepted_method_runs(method):
    obj = partial(lambda x: ((x - 0.3) ** 2).sum())
    _, x = run_optimization(obj, np.array([0.5, 0.5]), method, [(0.0, 1.0)] * 2, [{"type": "eq", "fun": _eq}])
    assert np.all(np.isfinite(x))


def test_help_prints_without_reading_inputs_or_creating_folders(tmp_path):
    for pkg in ("kinopt", "config"):
        shutil.copytree(ROOT / pkg, tmp_path / pkg, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "config_loader.py", tmp_path)
    shutil.copy(ROOT / "config.toml", tmp_path)  # data/ does not exist here
    before = sorted(p.name for p in tmp_path.iterdir())
    run = subprocess.run([sys.executable, "-m", "kinopt.local", "--help"], cwd=tmp_path, capture_output=True,
                         text=True, env={**os.environ, "PYTHONPATH": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"})
    assert run.returncode == 0, run.stderr[-2000:]
    assert "usage:" in run.stdout and "--method" in run.stdout
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_config_cli_kinopt_runs_local_and_forwards_options(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "_run", seen.append)
    result = CliRunner().invoke(cli.app, ["kinopt", "--method", "scipy-slsqp", "--copy_to_ode_data_dir"])
    assert result.exit_code == 0, result.output
    assert seen == [["kinopt.local", "--method", "scipy-slsqp", "--copy_to_ode_data_dir"]]


def test_config_cli_has_no_broken_commands_or_options():
    commands = {c.name or c.callback.__name__ for c in cli.app.registered_commands}
    assert commands == {"kinopt", "clean"}
    sub = CliRunner().invoke(cli.app, ["kinopt", "--help"]).output
    assert "--mode" not in sub and "--conf" not in sub


def test_clean_leaves_environments_and_git_alone(tmp_path, monkeypatch):
    for d in (".pixi/envs/dev/lib/build", ".git/objects/__pycache__", ".venv/x/dist", "kinopt/__pycache__"):
        (tmp_path / d).mkdir(parents=True)
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    assert CliRunner().invoke(cli.app, ["clean"]).exit_code == 0
    assert (tmp_path / ".pixi/envs/dev/lib/build").exists()
    assert (tmp_path / ".git/objects/__pycache__").exists()
    assert (tmp_path / ".venv/x/dist").exists()
    assert not (tmp_path / "kinopt/__pycache__").exists()


def test_kinopt_local_without_a_config_toml(tmp_path):
    import shutil
    # a copy of the package without config.toml, run from an empty folder
    for name in ("kinopt", "config", "processing", "config_loader.py"):
        src = ROOT / name
        (shutil.copytree if src.is_dir() else shutil.copy2)(src, tmp_path / "code" / name)
    work = tmp_path / "work"
    work.mkdir()
    env = {**os.environ, "PYTHONPATH": str(tmp_path / "code")}
    help_ = subprocess.run([sys.executable, "-m", "kinopt.local", "--help"], cwd=work, env=env, capture_output=True,
                           text=True)
    assert help_.returncode == 0 and "--config" in help_.stdout, help_.stderr[-2000:]
    run = subprocess.run([sys.executable, "-m", "kinopt.local"], cwd=work, env=env, capture_output=True, text=True)
    assert run.returncode == 2 and "Traceback" not in run.stderr and "--config" in run.stderr, run.stderr[-2000:]
