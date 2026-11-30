"""Convergence (#8 follow-up): SLSQP with the exact gradient; a start is accepted only if it converged, keeps the
constraints within 1e-10 and passes the KKT check; the selected start is the best accepted one."""
import io
import json
import logging
import zipfile

import numpy as np
import pandas as pd
import pytest

from kinopt.local.opt import optrun
from kinopt.local.opt.optrun import StartOutcome, select_start


def test_slsqp_gets_the_exact_gradient_and_the_tight_tolerance(monkeypatch):
    seen = {}
    real = optrun.minimize

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(optrun, "minimize", spy)
    from kinopt.local.optcon.construct import SumToOne
    obj = lambda x: (x[0] - 0.2) ** 2 + (x[1] - 0.9) ** 2  # noqa: E731
    cons = [{"type": "eq", "fun": SumToOne(0, 2)}]
    res, x = optrun.run_optimization(obj, np.array([0.5, 0.5]), "scipy-slsqp", [(0, 1), (0, 1)], cons)
    assert callable(seen["jac"]) and seen["options"]["ftol"] == optrun.SLSQP_FTOL <= 1e-10
    np.testing.assert_allclose(x, [0.15, 0.85], atol=1e-8)
    assert res.kkt_passed and res.kkt_stationarity < 1e-8 and res.maxcv <= 1e-10


def _outcome(i, fun, accepted):
    return StartOutcome(start_id=i, seed=i, result=None, optimized_params=np.zeros(2), fun=fun, success=True,
                        constr_violation=0.0, runtime_s=1.0, max_residual=0.0, kkt_stationarity=0.0 if accepted else 1.0,
                        kkt_passed=accepted, accepted=accepted)


def test_selection_takes_the_best_accepted_start():
    outs = [_outcome(0, 0.10, False), _outcome(1, 0.30, True), _outcome(2, 0.20, True)]
    assert select_start(outs).start_id == 2


def test_selection_falls_back_with_a_warning_when_no_start_is_accepted(caplog):
    outs = [_outcome(0, 0.30, False), _outcome(1, 0.20, False)]
    with caplog.at_level(logging.WARNING):
        best = select_start(outs, logger=logging.getLogger("kinopt"))
    assert best.start_id == 1 and any("No start passed" in r.message for r in caplog.records)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from kinopt import api
    from test_api import write_project
    proj = write_project(tmp_path_factory.mktemp("accept"), n_starts=4)
    cfg = api.load_config(proj / "config.toml", plots=False, fit_analysis=False, report=False, n_jobs=1)
    return api.run(cfg)


def test_every_start_records_its_kkt_verdict_and_the_selected_start_is_accepted(run):
    ms = pd.read_csv(run.results_dir / "multistart_summary.csv")
    for col in ("max_residual", "kkt_stationarity", "kkt_passed", "accepted"):
        assert col in ms.columns, col
    expected = ms["success"] & (ms["max_residual"] <= 1e-10) & ms["kkt_passed"]
    assert (ms["accepted"] == expected).all()
    assert ms["accepted"].sum() >= len(ms) / 2
    rc = json.loads((run.results_dir / "run_config.json").read_text())
    selected = ms.set_index("start_id").loc[rc["selected_start"]]
    assert selected["accepted"] and selected["fun"] == ms.loc[ms["accepted"].astype(bool), "fun"].min()
    assert rc["kkt"]["passed"]


def test_the_bundle_carries_the_per_start_verdict(run):
    ms = pd.read_csv(run.results_dir / "multistart_summary.csv").sort_values("start_id")
    with zipfile.ZipFile(run.bundle) as zf:
        name = next(n for n in zf.namelist() if n.endswith("tables/multistart.parquet"))
        table = pd.read_parquet(io.BytesIO(zf.read(name))).sort_values("start")
    assert {"kkt_stationarity", "kkt_passed", "accepted"} <= set(table.columns)
    assert table["accepted"].tolist() == ms["accepted"].tolist()
    assert table["kkt_passed"].tolist() == ms["kkt_passed"].tolist()
