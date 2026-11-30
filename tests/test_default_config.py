"""Approved defaults (release 0.10.0): SciPy SLSQP with hard constraints, 64 starts, jitter 0.10."""
import sys

from config_loader import load
from kinopt.local.config import constants


def test_default_method_is_scipy_slsqp(monkeypatch):
    assert load("local", "kinopt")["method"] == "scipy-slsqp"
    monkeypatch.setattr(sys, "argv", ["kinopt"])
    assert constants.parse_args()[7] == "scipy-slsqp"


def test_default_multistart_settings():
    cfg = load("local", "kinopt")
    assert cfg["n_starts"] == 64 and cfg["jitter_scale"] == 0.10
    assert constants.N_STARTS == 64 and constants.JITTER_SCALE == 0.10
