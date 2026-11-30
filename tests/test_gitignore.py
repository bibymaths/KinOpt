"""The exclusions AGENTS.md lists are ignored by git, at the root and in subfolders."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PATHS = [
    ".pixi/x", ".venv/x", "__pycache__/x.pyc", "kinopt/__pycache__/x.pyc", ".pytest_cache/x", "dist/x", "build/x",
    "kinopt.egg-info/x", "logs/x.log", "kinopt/local/logs/x.log", "results_k1fix_v2/x", "kinopt/results_x/y",
]


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="needs a git checkout")
@pytest.mark.parametrize("path", PATHS)
def test_agents_md_exclusions_are_ignored(path):
    r = subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT)
    assert r.returncode == 0, f"{path} is not ignored"
