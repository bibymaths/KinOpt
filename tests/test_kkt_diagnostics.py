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


def test_estimated_multipliers_are_fast_on_a_degenerate_kinopt_sized_problem():
    # Sites with one kinase have alpha = 1: the sum-to-one row and the upper bound coincide (rank-deficient
    # system, as on real inputs); an iterative least-squares solver did not finish on such a problem.
    import time
    rng = np.random.default_rng(0)
    sizes = np.r_[np.ones(25, dtype=int), rng.integers(2, 7, size=40)]
    n = int(sizes.sum())
    A = np.zeros((len(sizes), n))
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    for i, (s, k) in enumerate(zip(starts, sizes)):
        A[i, s:s + k] = 1.0
    b = np.ones(len(sizes))
    x = np.zeros(n)
    for s, k in zip(starts, sizes):
        x[s] = 1.0  # one parameter per group at 1 (at its upper bound if the group has one member), the rest at 0
    lam = rng.normal(size=len(sizes))
    mu = np.where(x == 0, rng.uniform(0.1, 1.0, size=n), 0.0)
    grad = -A.T @ lam + mu
    t = time.time()
    rep = kkt_diagnostics(grad, x, A, b, np.zeros(n), np.ones(n))
    assert time.time() - t < 10
    assert rep.source == "estimated" and rep.passed, rep.conditions


def test_residuals_are_never_negative_zero():
    grad = np.array([1.0, 1.0])
    rep = kkt_diagnostics(grad, np.array([0.5, 0.5]), np.ones((1, 2)), np.ones(1), np.zeros(2), np.ones(2))
    assert all(np.copysign(1.0, r) > 0 for r in rep.conditions["residual"]), rep.conditions
