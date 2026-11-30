"""n_starts and jitter_scale can be set in config ([kinopt]); without the keys they keep the previous values."""
import sys

import pytest

import kinopt.local.__main__ as kmain
from config_loader import load
from kinopt.local.config import constants


class _Stop(Exception):
    pass


def test_defaults_match_previous_hard_coded_values():
    cfg = load("local", "kinopt")
    if "n_starts" not in cfg:
        assert constants.N_STARTS == 10
    if "jitter_scale" not in cfg:
        assert constants.JITTER_SCALE == 0.20


def test_main_passes_configured_multistart_settings(monkeypatch):
    seen = {}

    def capture(**kwargs):
        seen.update(kwargs)
        raise _Stop

    monkeypatch.setattr(kmain, "N_STARTS", 64)
    monkeypatch.setattr(kmain, "JITTER_SCALE", 0.10)
    monkeypatch.setattr(kmain, "multistart_run_optimization", capture)
    monkeypatch.setattr(sys, "argv", ["kinopt"])
    with pytest.raises(_Stop):
        kmain.main()
    assert seen["n_starts"] == 64
    assert seen["jitter_scale"] == 0.10
    assert seen["base_seed"] == 20260115
