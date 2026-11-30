"""SLSQP constraints evaluated as one fast vector function, with results identical to the per-constraint path (#6)."""
from functools import partial

import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from kinopt.local.optcon import build_constraints
from kinopt.local.optcon.construct import SumToOne
from kinopt.local.opt import optrun
from test_scipy_slsqp import _problem


def test_constraints_carry_their_slices_and_values():
    m, obj, p0, bounds, constraints = _problem()
    assert all(isinstance(c["fun"], SumToOne) for c in constraints)
    for c in constraints:
        f = c["fun"]
        assert float(f(p0)) == float(jnp.sum(p0[f.start:f.start + f.count]) - 1)


def test_fast_constraints_give_the_identical_result():
    m, obj, p0, bounds, constraints = _problem()
    _, x_fast = optrun.run_optimization(obj, p0, "scipy-slsqp", bounds, constraints)
    # The previous path: one eager JAX call per constraint, finite differences per constraint.
    plain = [{"type": "eq", "fun": (lambda x, f=c["fun"]: jnp.sum(x[f.start:f.start + f.count]) - 1)}
             for c in constraints]
    _, x_old = optrun.run_optimization(obj, p0, "scipy-slsqp", bounds, plain)
    np.testing.assert_array_equal(x_fast, x_old)
