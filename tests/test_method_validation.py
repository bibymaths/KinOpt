"""KinOpt's constraints are hard constraints: no method may run without them."""
import numpy as np
import pytest
from scipy.optimize import LinearConstraint

from kinopt.local.opt.optrun import run_optimization


def _quadratic(x):
    return (x * x).sum()


def test_trust_constr_is_rejected():
    with pytest.raises(ValueError, match="trust-constr"):
        run_optimization(_quadratic, np.array([0.5, 0.5]), "trust-constr", [(0.0, 1.0)] * 2, [])


@pytest.mark.parametrize("method", ["projected-gradient", "lbfgsb", "slsqp", "non-negative", "unconstrained"])
def test_penalty_methods_refuse_constraints_they_cannot_apply(method):
    # A constraint that is not a {"type", "fun"} dict used to be skipped silently by the penalty.
    constraint = LinearConstraint(np.ones((1, 2)), lb=1, ub=1)
    with pytest.raises(TypeError, match="constraint"):
        run_optimization(_quadratic, np.array([0.5, 0.5]), method, [(0.0, 1.0)] * 2, [constraint])
