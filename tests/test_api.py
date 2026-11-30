"""Library API: load_config, validate_inputs, run, read_results; the CLI and the API give identical results."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import kinopt
from kinopt import api
from test_k1_kinase_ordering import INPUT2_ROWS, SERIES_ROWS, _full_df

ROOT = Path(__file__).resolve().parents[1]


def write_project(folder, n_starts=2):
    """A small synthetic project: data/input1.csv, data/input2.csv and a config.toml with few starts."""
    data = Path(folder) / "data"
    data.mkdir(parents=True, exist_ok=True)
    _full_df().to_csv(data / "input1.csv", index=False)
    pd.DataFrame([{"GeneID": g, "Psite": p, "Kinase": "{" + ",".join(k) + "}"} for g, p, k in INPUT2_ROWS]).to_csv(
        data / "input2.csv", index=False)
    cfg = (ROOT / "config.toml").read_text()
    cfg = cfg.replace('results_dir   = "results_test"', 'results_dir   = "results"')
    cfg = cfg.replace('logs_dir      = "results_test/logs"', 'logs_dir      = "results/logs"')
    cfg = cfg.replace("n_starts = 64", f"n_starts = {n_starts}")
    (Path(folder) / "config.toml").write_text(cfg)
    return Path(folder)


def test_public_api_names():
    for name in ("RunConfig", "load_config", "validate_inputs", "run", "read_results"):
        assert hasattr(api, name), name
    assert kinopt.__version__


def test_load_config_reads_toml_and_applies_overrides(tmp_path):
    proj = write_project(tmp_path)
    cfg = api.load_config(proj / "config.toml", n_starts=3, prediction_transform="softplus")
    assert cfg.input1 == proj / "data" / "input1.csv" and cfg.results_dir == proj / "results"
    assert (cfg.method, cfg.n_starts, cfg.jitter_scale, cfg.start_seed) == ("scipy-slsqp", 3, 0.10, 20260115)
    assert cfg.prediction_transform == "softplus"
    with pytest.raises(ValueError):
        api.load_config(proj / "config.toml", method="trust-constr")
    with pytest.raises(TypeError):
        api.load_config(proj / "config.toml", not_a_setting=1)


def test_validate_inputs_reports_problems(tmp_path):
    proj = write_project(tmp_path)
    ok = api.validate_inputs(proj / "data" / "input1.csv", proj / "data" / "input2.csv")
    assert ok.ok and ok.errors.empty
    assert ok.coverage["sites"] == 4 and ok.coverage["kinases"] == 3 and ok.coverage["kinases_with_series"] == 3

    bad2 = pd.read_csv(proj / "data" / "input2.csv")
    bad2 = pd.concat([bad2, pd.DataFrame([{"GeneID": "SUB9", "Psite": "S_9", "Kinase": "{NOPE}"},
                                          {"GeneID": "SUB1", "Psite": "S_10", "Kinase": "{MK}"}])])
    bad2.to_csv(tmp_path / "bad2.csv", index=False)
    rep = api.validate_inputs(proj / "data" / "input1.csv", tmp_path / "bad2.csv")
    codes = set(rep.checks.loc[rep.checks.status != "ok", "check"])
    assert {"site without input1 row", "kinase without series", "duplicated site"} <= codes
    assert not rep.ok

    pd.read_csv(proj / "data" / "input1.csv").drop(columns=["x3"]).to_csv(tmp_path / "bad1.csv", index=False)
    rep = api.validate_inputs(tmp_path / "bad1.csv", proj / "data" / "input2.csv")
    assert "missing columns" in set(rep.errors["check"])


def test_run_writes_results_kkt_and_provenance(tmp_path):
    proj = write_project(tmp_path)
    cfg = api.load_config(proj / "config.toml", plots=False, fit_analysis=False, report=False, n_jobs=1)
    res = api.run(cfg)
    assert res.workbook == proj / "results" / "kinopt_results.xlsx" and res.workbook.exists()
    sheets = pd.read_excel(res.workbook, sheet_name=None)
    assert {"Alpha Values", "Beta Values", "Summary", "Observed", "Estimated", "Residuals", "KKT",
            "KKT Multipliers"} <= set(sheets)
    assert set(sheets["KKT"]["condition"]) == {"stationarity", "primal feasibility", "dual feasibility",
                                               "complementary slackness"}
    prov = json.loads((proj / "results" / "run_config.json").read_text())
    assert prov["config"]["prediction_transform"] == "none" and prov["config"]["start_seed"] == 20260115
    assert len(prov["seeds"]) == 2 and prov["kinopt_version"] == kinopt.__version__
    # KKT cross-check: the same gradient with least-squares-estimated multipliers
    est = prov["kkt"]["estimated_multipliers"]
    assert est["source"] == "estimated" and {c["condition"] for c in est["conditions"]} == set(sheets["KKT"]["condition"])
    out = api.read_results(proj / "results")
    assert out.best_objective == pytest.approx(res.best_objective)
    assert len(out.multistart) == 2 and "Alpha Values" in out.sheets


def test_cli_and_api_give_identical_results(tmp_path):
    cli_proj = write_project(tmp_path / "cli")
    api_proj = write_project(tmp_path / "api")
    env = {**os.environ, "PYTHONPATH": str(ROOT), "MPLBACKEND": "Agg"}
    run = subprocess.run([sys.executable, "-m", "kinopt", "run", "--config", str(cli_proj / "config.toml"),
                          "--no-plots", "--no-fit-analysis", "--no-report"],
                         cwd=cli_proj, capture_output=True, text=True, env=env, timeout=600)
    assert run.returncode == 0, run.stderr[-3000:]
    api.run(api.load_config(api_proj / "config.toml", plots=False, fit_analysis=False, report=False))
    a = pd.read_excel(cli_proj / "results" / "kinopt_results.xlsx", sheet_name=None)
    b = pd.read_excel(api_proj / "results" / "kinopt_results.xlsx", sheet_name=None)
    for sheet, col in (("Alpha Values", "Alpha"), ("Beta Values", "Beta")):
        np.testing.assert_array_equal(a[sheet][col].to_numpy(), b[sheet][col].to_numpy())
    np.testing.assert_array_equal(a["Estimated"].iloc[:, 2:].to_numpy(float), b["Estimated"].iloc[:, 2:].to_numpy(float))


def test_quiet_run_keeps_the_console_clean_and_the_log_complete(tmp_path, capfd):
    proj = write_project(tmp_path)
    cfg = api.load_config(proj / "config.toml", plots=False, fit_analysis=False, report=False, bundle=False, n_jobs=1)
    api.run(cfg, quiet=True)
    out, err = capfd.readouterr()
    assert "INFO" not in out + err and "\\begin{table}" not in out + err
    log = "".join(p.read_text() for p in (proj / "results" / "logs").glob("*.log"))
    assert "Started" in log and "KKT diagnostics" in log
