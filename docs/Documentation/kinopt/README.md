# KinOpt Optimization Package

The `kinopt` package contains the kinase-phosphorylation optimization workflow.

---

## Model

For each phosphosite *i* in `input2`, with kinases *k* listed for it:

$$
\hat P_i(t) = \max\Big(0,\ \sum_{k} \alpha_{ik}\, a_k(t)\Big), \qquad
a_k(t) = \sum_{j} \beta_{kj}\, X_{kj}(t)
$$

- $X_{kj}(t)$ are the time series of kinase *k* in `input1`: its protein row and its own phosphosite rows. The
  β of a kinase's own sites carry the effect of its (auto)phosphorylation on its activity $a_k$.
- Constraints: $0 \le \alpha_{ik} \le 1$ with $\sum_k \alpha_{ik} = 1$ for every site; $\beta_{kj}$ between
  `lower_bound` and `upper_bound` with $\sum_j \beta_{kj} = 1$ for every kinase.
- The objective is the loss between the observed site series and $\hat P_i(t)$ (see [Metrics](../metrics.md)). The
  prediction is clipped at 0 inside the objective; a site predicted below zero at every time point therefore has a
  zero gradient ([issue #4](https://github.com/bibymaths/KinOpt/issues/4)).

Each kinase's rows and its β use one ordering (sorted kinase names). Releases before 0.10.0 laid the rows out in
the order kinases first appear in `input2` and so applied β to other kinases' series (defect K1, fixed in 0.10.0).

---

## Package Structure

```text
kinopt/
├── __init__.py
├── fitanalysis/
│   ├── __init__.py
│   ├── __main__.py
│   └── helpers/
├── local/
│   ├── __init__.py
│   ├── __main__.py
│   ├── config/
│   ├── exporter/
│   ├── objfn/
│   ├── opt/
│   ├── optcon/
│   └── utils/
└── optimality/
    ├── __init__.py
    ├── checks.py
    └── KKT.py        # deprecated alias of checks (removed in 0.11)
```

---

## `kinopt.local`

`kinopt.local` runs the constrained optimization. It contains:

- The objective function (JAX, `jax.numpy`, float64) in `objfn`.
- Input, parameter and constraint construction in `optcon`.
- The solvers and the multistart in `opt`: SciPy SLSQP with hard constraints (`scipy-slsqp`, default) and the
  penalty-based JAXopt methods (approximate options). See the
  [Configuration Reference](../configuration.md#solver-methods-method).
- Export helpers in `exporter` and data and parameter utilities in `utils`.

Inputs that cannot be mapped stop the run with an error: a site in `input2` without an `input1` row, a site listed
twice in `input2`, or a kinase without any `input1` series.

Run it with:

```bash
pixi run kinopt-local
```

or:

```bash
PYTHONPATH=. python -m kinopt.local [--method scipy-slsqp] [--copy_to_ode_data_dir]
```

### Outputs (in `paths.results_dir`)

| Path | Content |
|---|---|
| `kinopt_results.xlsx` | Sheets `Alpha Values`, `Beta Values`, `Summary`, `Observed`, `Estimated`, `Residuals` (best start) |
| `General/multistart_summary.csv` | Objective, success and constraint violation of every start |
| `General/multistart_params.npz` | Parameter vector of every start |
| `General/` | Also the analysis plots and tables (goodness of fit, parameter distributions, constraint residuals, observed range, kinase-substrate table) |
| `<GENE>/` | Per-gene fit and residual plots (one folder per fitted gene) |
| `report.html` | Report of all plots and tables |
| `logs/` | Run log |

`Estimated` holds the prediction clipped at 0. The `Summary` row labelled "SSE" holds the objective value of the
configured loss, not a sum of squares ([issue #5](https://github.com/bibymaths/KinOpt/issues/5)). The workbook is
copied into `paths.ode_data_dir` only with `--copy_to_ode_data_dir`.

---

## `kinopt.fitanalysis`

`kinopt.fitanalysis` provides post-fit analysis helpers for reviewing optimization outputs (goodness of fit, PCA and
t-SNE of the parameters, parameter distributions, kinase-substrate tables). It runs at the end of `kinopt.local`
on that run's workbook. To run it again on an existing results folder (the workbook at the top of
`paths.results_dir`), use `python -m kinopt.fitanalysis` or the task `pixi run kinopt-fitanalysis`.

---

## `kinopt.optimality`

`kinopt.optimality` checks the results against the constraints within a tolerance (Σα = 1 per site, Σβ = 1 per
kinase, 0 ≤ α ≤ 1, β within its bounds) and summarizes residuals and observed values, used to inspect
optimization results after a run.
