"""Objective function of the local kinase-weight fit.

Re-exports the prediction and objective functions of ``kinopt.local.objfn.minfn`` under public names:
``estimated_series`` (predicted site time series) and ``objective_wrapper`` (scalar loss for the optimizer).
"""
from kinopt.local.objfn.minfn import _estimated_series, _objective_wrapper

estimated_series = _estimated_series
objective_wrapper = _objective_wrapper
