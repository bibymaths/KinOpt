"""Names of the optimization methods that ``kinopt.local`` accepts (command line and config.toml).

Kept free of heavy imports, so that the command line can validate ``--method`` without loading JAX.
``run_optimization`` (``kinopt.local.opt.optrun``) dispatches on the same names; a test checks that every
name here runs there.
"""

#: Method name -> short description. ``scipy-slsqp`` is the default and the only method that keeps the
#: sum-to-one constraints as hard constraints; the others are JAXopt methods with a penalty (approximate).
METHODS = {
    "scipy-slsqp": "SciPy SLSQP; sum-to-one constraints and bounds are hard constraints (default)",
    "projected-gradient": "JAXopt ProjectedGradient in the bounds; sums by penalty (approximate)",
    "lbfgsb": "JAXopt LBFGSB in the bounds; sums by penalty (approximate)",
    "slsqp": "compatibility name: JAXopt LBFGSB in the bounds; sums by penalty (approximate), not SciPy",
    "non-negative": "JAXopt ProjectedGradient onto x >= 0; sums by penalty (approximate)",
    "unconstrained": "JAXopt LBFGS without bounds; sums by penalty (approximate)",
}

#: Alternative spellings accepted for the methods above.
METHOD_ALIASES = {
    "l-bfgs-b": "lbfgsb",
    "lbfgs-b": "lbfgsb",
    "projected_gradient": "projected-gradient",
    "nonnegative": "non-negative",
    "lbfgs-unconstrained": "unconstrained",
}
