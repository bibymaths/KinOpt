"""Local (gradient-based) estimation of kinase weights for KinOpt.

Fits the alpha weights (kinase on phosphosite) and beta weights (kinase protein and site series in the
kinase activity) to the phosphosite time series. The default solver is SciPy SLSQP with hard sum-to-one
constraints; JAXopt solvers with a quadratic constraint penalty are also available. Run it with
``python -m kinopt.local``.
"""
