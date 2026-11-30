"""The console entry points end with a clean exit: output flushed, Python exit handlers run, the exit status kept,
and no native (C++) teardown (a native library aborted the process there: "terminate called without an active
exception", issue #13)."""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _run(code):
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=ROOT, capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(ROOT)}, timeout=120)


@pytest.mark.parametrize("body, status", [("return 3", 3), ("return None", 0), ("return object()", 0),
                                          ("raise SystemExit(2)", 2), ("raise SystemExit('bad usage')", 1),
                                          ("raise RuntimeError('boom')", 1)])
def test_status_output_and_exit_handlers(body, status):
    r = _run(f"""
        import atexit
        from kinopt._exit import run_and_exit
        atexit.register(lambda: print("exit handler ran", flush=False))
        def main():
            print("work done", end="")
            {body}
        run_and_exit(main)
        print("not reached")
    """)
    assert r.returncode == status, r.stderr
    assert r.stdout.startswith("work done") and "exit handler ran" in r.stdout and "not reached" not in r.stdout
    if "boom" in body:
        assert "RuntimeError: boom" in r.stderr
    if "bad usage" in body:
        assert "bad usage" in r.stderr


def test_console_scripts_use_the_clean_exit():
    import tomllib
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"]
    assert scripts == {"kinopt": "kinopt.cli:console_main", "kinopt-local": "kinopt.local.__main__:console_main",
                       "kinopt-app": "kinopt.app.__main__:console_main"}
    for module in ("kinopt/__main__.py", "kinopt/local/__main__.py", "kinopt/app/__main__.py"):
        assert "console_main" in (ROOT / module).read_text(), module


def test_python_m_kinopt_exit_status():
    r = subprocess.run([sys.executable, "-m", "kinopt", "bundle", "--check", "/nonexistent.kinopt"], cwd=ROOT,
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)}, timeout=120)
    assert r.returncode == 1 and "INVALID" in r.stdout
