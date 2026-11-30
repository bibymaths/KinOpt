"""The scipy-slsqp method keeps the KinOpt constraints as hard constraints (no penalty)."""
from functools import partial

import numpy as np
import pytest

from test_k1_kinase_ordering import INPUT2_ROWS, _build, _full_df, _interact_df
from kinopt.local.objfn import objective_wrapper
from kinopt.local.opt.optrun import run_optimization
from kinopt.local.optcon import build_constraints, compute_time_weights


def _problem():
    m = _build(_full_df(), _interact_df(INPUT2_ROWS))
    t_max, P_dense, time_weights = compute_time_weights(m.P_array, "weighted")
    n_beta = int(np.sum(m.kinase_beta_counts))
    rng = np.random.default_rng(5)
    p0 = np.concatenate([rng.uniform(0.0, 1.0, m.total_alpha), rng.uniform(-4.0, 4.0, n_beta)])
    bounds = [(0.0, 1.0)] * m.total_alpha + [(-4.0, 4.0)] * n_beta
    constraints = build_constraints("scipy-slsqp", m.gene_kinase_counts, m.unique_kinases, m.total_alpha,
                                    m.kinase_beta_counts, len(p0))
    obj = partial(objective_wrapper, P_init_dense=P_dense, t_max=t_max, gene_alpha_starts=m.gene_alpha_starts,
                  gene_kinase_counts=m.gene_kinase_counts, gene_kinase_idx=m.gene_kinase_idx,
                  total_alpha=m.total_alpha, kinase_beta_starts=m.kinase_beta_starts,
                  kinase_beta_counts=m.kinase_beta_counts, K_data=m.K_data, K_indices=m.K_indices,
                  K_indptr=m.K_indptr, time_weights=time_weights, loss_type="weighted")
    return m, obj, p0, bounds, constraints


def _max_residual(m, x):
    res = []
    for s, c in zip(m.gene_alpha_starts, m.gene_kinase_counts):
        res.append(abs(x[s:s + c].sum() - 1.0))
    for s, c in zip(m.kinase_beta_starts, m.kinase_beta_counts):
        res.append(abs(x[m.total_alpha + s:m.total_alpha + s + c].sum() - 1.0))
    return max(res)


def test_scipy_slsqp_meets_constraints_and_bounds_exactly():
    m, obj, p0, bounds, constraints = _problem()
    result, x = run_optimization(obj, p0, "scipy-slsqp", bounds, constraints)
    lb, ub = np.array(bounds).T
    assert result.success, result.message
    assert _max_residual(m, x) <= 1e-10
    assert np.all(x >= lb) and np.all(x <= ub)
    assert result.fun < float(obj(p0))
    # result.fun comes from the jitted objective; jit and eager evaluation may differ in the last bit (XLA).
    assert result.fun == pytest.approx(float(obj(x)), rel=1e-12, abs=0.0)
    for attr in ("message", "nit", "nfev", "constr_violation"):
        assert hasattr(result, attr)
    assert result.constr_violation <= 1e-20
