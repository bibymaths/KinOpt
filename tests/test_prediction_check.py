"""Negative predictions (0.11.0, default prediction_transform none): a flag per site, a warning, workbook and bundle."""
import logging

import numpy as np
import pandas as pd

from kinopt.local.utils.params import prediction_check


def test_flag_per_site_and_warning(caplog):
    sites = [("A", "S1"), ("B", None), ("C", "T3")]
    raw = np.array([[0.5, 0.2, 0.1], [0.3, -0.01, 0.4], [-0.2, -0.3, 0.0]])
    with caplog.at_level(logging.WARNING, logger="kinopt"):
        table = prediction_check(sites, raw, logger=logging.getLogger("kinopt"))
    assert list(table.columns) == ["Gene", "Psite", "min_prediction", "negative_points", "negative"]
    assert table["negative"].tolist() == [False, True, True]
    assert table["negative_points"].tolist() == [0, 1, 2]
    np.testing.assert_allclose(table["min_prediction"], [0.1, -0.01, -0.3])
    assert any("negative" in r.message and "B" in r.message and "C T3" in r.message for r in caplog.records)


def test_no_warning_without_negative_predictions(caplog):
    with caplog.at_level(logging.WARNING, logger="kinopt"):
        table = prediction_check([("A", "S1")], np.array([[0.0, 0.1]]), logger=logging.getLogger("kinopt"))
    assert not table["negative"].any() and not caplog.records


def test_run_writes_the_check_to_the_workbook_and_bundle(tmp_path):
    from kinopt import api
    from kinopt.bundle import check_bundle
    from test_api import write_project
    proj = write_project(tmp_path)
    cfg = api.load_config(proj / "config.toml", plots=False, fit_analysis=False, report=False, n_jobs=1)
    res = api.run(cfg)
    sheets = pd.read_excel(res.workbook, sheet_name=None)
    check = sheets["Prediction Check"]
    assert len(check) == len(sheets["Observed"]) and check["negative"].dtype == bool
    summary = dict(zip(sheets["Summary"]["Metric"], sheets["Summary"]["Value"]))
    assert summary["Sites with a negative prediction"] == int(check["negative"].sum())
    import io, zipfile
    with zipfile.ZipFile(res.bundle) as zf:
        name = next(n for n in zf.namelist() if n.endswith("tables/prediction_check.parquet"))
        table = pd.read_parquet(io.BytesIO(zf.read(name)))
    assert list(table.columns)[:5] == ["protein", "psite", "min_prediction", "negative_points", "negative"]
    assert check_bundle(res.bundle).ok
