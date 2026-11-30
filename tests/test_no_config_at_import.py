"""Importing KinOpt reads no configuration: the library works without a config.toml (paths passed explicitly)."""
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_every_module_imports_without_a_config_toml(tmp_path):
    for pkg in ("kinopt", "config"):
        shutil.copytree(ROOT / pkg, tmp_path / pkg, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "config_loader.py", tmp_path)  # no config.toml anywhere above tmp_path
    mods = []
    for path in sorted((tmp_path / "kinopt").rglob("*.py")):
        rel = path.relative_to(tmp_path).with_suffix("")
        parts = rel.parts[:-1] if rel.name == "__init__" else rel.parts
        if parts[-1] not in ("__main__", "KKT"):
            mods.append(".".join(parts))
    code = textwrap.dedent(f"""
        import importlib
        for m in {mods!r}:
            importlib.import_module(m)
        print("imported", len({mods!r}))
    """)
    run = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"})
    assert run.returncode == 0, run.stderr[-3000:]
