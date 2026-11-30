"""n_starts and jitter_scale can be set in config ([kinopt]); without the keys they keep the previous values."""
import sys

import pytest

import kinopt.local.__main__ as kmain
from config_loader import load
from kinopt.local.config import constants
from test_k1_kinase_ordering import INPUT2_ROWS, _full_df, _interact_df


class _Stop(Exception):
    pass


def test_defaults_match_previous_hard_coded_values():
    cfg = load("local", "kinopt")
    if "n_starts" not in cfg:
        assert constants.N_STARTS == 10
    if "jitter_scale" not in cfg:
        assert constants.JITTER_SCALE == 0.20


def test_run_passes_configured_multistart_settings(monkeypatch, tmp_path):
    from kinopt import api
    from kinopt.local.opt import optrun
    from test_api import write_project

    seen = {}

    def capture(**kwargs):
        seen.update(kwargs)
        raise _Stop

    monkeypatch.setattr(optrun, "multistart_run_optimization", capture)
    config = api.load_config(write_project(tmp_path, n_starts=64) / "config.toml", jitter_scale=0.10)
    with pytest.raises(_Stop):
        api.run(config)
    assert seen["n_starts"] == 64
    assert seen["jitter_scale"] == 0.10
    assert seen["base_seed"] == 20260115
