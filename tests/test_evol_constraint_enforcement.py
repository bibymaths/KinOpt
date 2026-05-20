import numpy as np

from kinopt.evol.objfn.minfnnsgaii import PhosphorylationOptimizationProblem
from kinopt.evol.opt.optrun import CONSTRAINT_TOL, constraint_violation, repair_candidate


def _sample_problem():
    P_initial = {("G1", "S1"): {"Kinases": ["K1", "K2"], "TimeSeries": np.array([1.0, 2.0])}}
    P_initial_array = np.array([[1.0, 2.0]], dtype=np.float64)
    K_index = {"K1": [("p1", 0)], "K2": [("p1", 1)]}
    K_array = np.array([[0.5, 0.4], [0.3, 0.2]], dtype=np.float64)
    gene_psite_counts = [2]
    beta_counts = {"K1": 1, "K2": 1}
    return PhosphorylationOptimizationProblem(
        P_initial, P_initial_array, K_index, K_array, gene_psite_counts, beta_counts
    )


def test_repair_enforces_group_sums_and_bounds():
    problem = _sample_problem()
    x_bad = np.array([2.0, -1.0, -5.0, 4.0], dtype=np.float64)

    assert constraint_violation(problem, x_bad) > CONSTRAINT_TOL

    x_fixed = repair_candidate(problem, x_bad)

    assert np.all(x_fixed >= np.asarray(problem.xl) - CONSTRAINT_TOL)
    assert np.all(x_fixed <= np.asarray(problem.xu) + CONSTRAINT_TOL)

    a0 = x_fixed[0:2].sum()
    b0 = x_fixed[2:3].sum()
    b1 = x_fixed[3:4].sum()

    assert abs(a0 - 1.0) <= CONSTRAINT_TOL
    assert abs(b0 - 1.0) <= CONSTRAINT_TOL
    assert abs(b1 - 1.0) <= CONSTRAINT_TOL
    assert constraint_violation(problem, x_fixed) <= CONSTRAINT_TOL
