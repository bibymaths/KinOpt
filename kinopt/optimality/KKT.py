"""Deprecated alias of `kinopt.optimality.checks` (removed in KinOpt 0.11).

The module computes constraint checks and summaries, not KKT conditions; it was renamed in 0.10.0. Import from
`kinopt.optimality.checks` instead.
"""
import warnings

from kinopt.optimality.checks import (  # noqa: F401  (re-exported)
    CONSTRAINT_TOL,
    generate_latex_table,
    log_constraint_check,
    plot_constraint_residuals,
    plot_observed_range,
    post_optimization_results,
    process_excel_results,
)

warnings.warn(
    "kinopt.optimality.KKT is deprecated; use kinopt.optimality.checks (KKT will be removed in KinOpt 0.11).",
    DeprecationWarning,
    stacklevel=2,
)
