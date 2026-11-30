"""Multistart selection: among feasible starts, success first, then the lowest objective."""
import numpy as np
import pytest

import kinopt.local.opt.optrun as optrun
from kinopt.local.opt.optrun import StartOutcome


def _outcome(start_id, fun, success, cv):
    return StartOutcome(start_id=start_id, seed=start_id, result=None, optimized_params=np.array([float(start_id)]),
                        fun=fun, success=success, constr_violation=cv, runtime_s=1.0)


def _select(monkeypatch, outcomes):
    by_id = {o.start_id: o for o in outcomes}
    monkeypatch.setattr(optrun, "_run_one_start", lambda start_id, *a, **k: by_id[start_id])
    _, params, _ = optrun.multistart_run_optimization(None, np.zeros(1), "scipy-slsqp", [(0, 1)], [],
                                                      n_starts=len(outcomes), n_jobs=1)
    return int(params[0])


def test_lowest_objective_wins_among_feasible_successful_starts(monkeypatch):
    # cv differences far below the feasibility tolerance must not outrank the objective
    outcomes = [_outcome(0, 0.639, True, 3.4e-31), _outcome(1, 0.179, True, 4.5e-29), _outcome(2, 0.5, True, 1e-30)]
    assert _select(monkeypatch, outcomes) == 1


def test_successful_start_preferred_over_lower_objective_unconverged(monkeypatch):
    outcomes = [_outcome(0, 0.1, False, 0.0), _outcome(1, 0.3, True, 1e-30)]
    assert _select(monkeypatch, outcomes) == 1


def test_feasible_start_preferred_over_infeasible(monkeypatch):
    outcomes = [_outcome(0, 0.01, True, 1.0), _outcome(1, 0.5, True, 1e-30)]
    assert _select(monkeypatch, outcomes) == 1


@pytest.mark.parametrize("cvs, expected", [((1e-3, 1e-1), 0), ((1e-1, 1e-3), 1)])
def test_infeasible_starts_ranked_by_violation(monkeypatch, cvs, expected):
    outcomes = [_outcome(0, 0.2, False, cvs[0]), _outcome(1, 0.1, False, cvs[1])]
    assert _select(monkeypatch, outcomes) == expected
