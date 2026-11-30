"""`kinopt readout` and `kinopt similarity`: the former scripts as subcommands, on a results folder."""
import pandas as pd
import pytest

from kinopt import api
from kinopt.analysis import network_readout
from kinopt.cli import main
from test_api import write_project


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    proj = write_project(tmp_path_factory.mktemp("readout_run"))
    cfg = api.load_config(proj / "config.toml", plots=False, fit_analysis=False, report=False, bundle=False,
                          n_jobs=1)
    api.run(cfg)
    return cfg


def test_network_readout_library(results):
    tables = network_readout(results.results_dir)
    for name in ("kinase_activity", "knockouts", "target_fragility", "edge_load", "curve_similarity"):
        assert name in tables and len(tables[name]) > 0


def test_readout_cli_writes_csvs(results, tmp_path):
    assert main(["readout", str(results.results_dir), "--out", str(tmp_path / "ro")]) == 0
    ko = pd.read_csv(tmp_path / "ro" / "knockouts.csv")
    assert {"kinase", "protein", "psite", "delta_auc_abs"} <= set(ko.columns)


def test_similarity_cli(results, tmp_path):
    out = tmp_path / "sim.csv"
    assert main(["similarity", str(results.results_dir), "--out", str(out)]) == 0
    sim = pd.read_csv(out)
    assert (sim["frechet"] >= 0).all() and len(sim) == 4
