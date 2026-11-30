"""KKT diagnostics (issue #8): multipliers and the four KKT residuals with pass/fail verdicts."""
import numpy as np
import pytest
from scipy.optimize import minimize

from kinopt.optimality.kkt_diagnostics import kkt_diagnostics

# min sum((x - c)^2)  s.t.  x0 + x1 + x2 = 1,  0 <= x <= 1.
# Known optimum: x = (0.65, 0.35, 0), lambda = 0.5 (grad f + A^T lambda - mu_l + mu_u = 0), mu_l[2] = 1.5.
C = np.array([0.9, 0.6, -0.5])
A = np.ones((1, 3))
B = np.ones(1)
LOWER, UPPER = np.zeros(3), np.ones(3)


def grad(x):
    return 2.0 * (x - C)


def test_known_optimum_passes_with_estimated_multipliers():
    x = np.array([0.65, 0.35, 0.0])
    rep = kkt_diagnostics(grad(x), x, A, B, LOWER, UPPER)
    assert rep.passed, rep.conditions
    assert set(rep.conditions["condition"]) == {"stationarity", "primal feasibility", "dual feasibility",
                                                "complementary slackness"}
    assert rep.source == "estimated"
    m = rep.multipliers.set_index(["kind", "index"])["value"]
    assert m[("equality", 0)] == pytest.approx(0.5, abs=1e-12)
    assert m[("lower", 2)] == pytest.approx(1.5, abs=1e-12)


def test_known_optimum_passes_with_solver_multipliers():
    r = minimize(lambda x: np.sum((x - C) ** 2), np.full(3, 1 / 3), jac=grad, method="SLSQP",
                 constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}], bounds=list(zip(LOWER, UPPER)))
    rep = kkt_diagnostics(grad(r.x), r.x, A, B, LOWER, UPPER, solver_multipliers=r.multipliers)
    assert rep.source == "solver"
    assert rep.passed, rep.conditions


def test_feasible_but_non_optimal_point_fails_stationarity():
    x = np.array([0.5, 0.3, 0.2])  # sums to 1, inside the bounds, not optimal
    rep = kkt_diagnostics(grad(x), x, A, B, LOWER, UPPER)
    verdict = rep.conditions.set_index("condition")["passed"]
    assert not rep.passed
    assert not verdict["stationarity"] and verdict["primal feasibility"]


def test_infeasible_point_fails_primal_feasibility():
    x = np.array([0.7, 0.4, 0.0])  # sums to 1.1
    rep = kkt_diagnostics(grad(x), x, A, B, LOWER, UPPER)
    assert not rep.conditions.set_index("condition")["passed"]["primal feasibility"]
