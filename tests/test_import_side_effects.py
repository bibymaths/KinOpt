"""Importing any module has no side effects: no files or folders are created and the working directory stays."""
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("kinopt", "processing", "config")


def _modules(root):
    mods = ["config_loader"]
    for pkg in PACKAGES:
        for path in sorted((root / pkg).rglob("*.py")):
            rel = path.relative_to(root).with_suffix("")
            parts = rel.parts[:-1] if rel.name == "__init__" else rel.parts
            if parts[-1] != "__main__":
                mods.append(".".join(parts))
    return mods


def _snapshot(root):
    found = set()
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        rel = os.path.relpath(d, root)
        found.add(rel)
        found.update(os.path.join(rel, f) for f in files)
    return found


def test_importing_every_module_creates_nothing_and_keeps_the_working_directory(tmp_path):
    # An isolated copy, so that config.toml (and every path in it) resolves inside tmp_path.
    for pkg in PACKAGES:
        shutil.copytree(ROOT / pkg, tmp_path / pkg, ignore=shutil.ignore_patterns("__pycache__", "raw", "*.csv"))
    for name in ("config_loader.py", "config.toml"):
        shutil.copy(ROOT / name, tmp_path / name)
    modules = _modules(tmp_path)
    before = _snapshot(tmp_path)
    script = textwrap.dedent(f"""
        import importlib, os
        moved = []
        for m in {modules!r}:
            cwd = os.getcwd()
            importlib.import_module(m)
            if os.getcwd() != cwd:
                moved.append(m)
                os.chdir(cwd)
        print("MOVED", moved)
    """)
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    run = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]
    assert "MOVED []" in run.stdout, run.stdout
    created = sorted(_snapshot(tmp_path) - before)
    assert created == [], f"import created: {created}"
