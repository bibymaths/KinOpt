# kinopt.local

Local (constrained) optimization of KinOpt: it fits, for every phosphosite, the weights α of its kinases (each in
[0, 1], summing to 1 per site) and, for every kinase, the weights β of its own protein and phosphosite series
(summing to 1 per kinase, within the configured bounds), so that
`clip(Σ_k α_ik Σ_j β_kj X_kj(t), 0)` matches the observed site series.

```text
kinopt/local/
├── __main__.py      # entry point: python -m kinopt.local (or the kinopt-local command)
├── config/          # constants and command-line options from config.toml; logging
├── exporter/        # results workbook, plots, multistart exports
├── objfn/           # JAX objective and prediction (minfn.py)
├── opt/             # solvers and the multistart (optrun.py)
├── optcon/          # input matrices, parameter layout, bounds, constraints (construct.py)
└── utils/           # data loading and scaling, report, parameter extraction and metrics
```

The default method is `scipy-slsqp` (SciPy SLSQP with the constraints and bounds as hard constraints), with 64 seeded
starts. The JAXopt methods (`projected-gradient`, `lbfgsb`, `non-negative`, `unconstrained`, and the compatibility
name `slsqp`) enforce the sum-to-one constraints with a penalty and are approximate. `trust-constr` is rejected.

Documentation: [Kinase Optimization](https://bibymaths.github.io/KinOpt/Documentation/kinopt/README.html),
[Configuration Reference](https://bibymaths.github.io/KinOpt/Documentation/configuration.html) and the
[API Reference](https://bibymaths.github.io/KinOpt/reference.html).
