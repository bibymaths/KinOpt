"""kinopt.optimality.checks is the module; the deprecated alias kinopt.optimality.KKT was removed in 0.11.0."""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _python(code):
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=ROOT, capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(ROOT)})


def test_checks_module_provides_the_functions():
    from kinopt.optimality import checks
    for name in ("process_excel_results", "post_optimization_results", "log_constraint_check",
                 "plot_constraint_residuals", "plot_observed_range", "CONSTRAINT_TOL"):
        assert hasattr(checks, name), name


def test_kkt_alias_is_removed():
    run = _python("""
        try:
            from kinopt.optimality import KKT
        except ImportError:
            print("removed")
    """)
    assert run.returncode == 0 and "removed" in run.stdout, run.stderr[-2000:]
    assert not (ROOT / "kinopt" / "optimality" / "KKT.py").exists()


def test_kinopt_local_does_not_use_the_deprecated_alias():
    run = _python("""
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import kinopt.local.__main__
        assert not [w for w in caught if "kinopt.optimality.KKT" in str(w.message)]
        print("ok")
    """)
    assert run.returncode == 0 and "ok" in run.stdout, run.stderr[-2000:]
