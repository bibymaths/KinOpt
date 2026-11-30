# kinopt.optimality

Checks of a KinOpt results workbook, run at the end of every `kinopt.local` run (`post_optimization_results`).

- **Constraint check**, within a tolerance (default `CONSTRAINT_TOL = 1e-10`): |Σα − 1| per site, |Σβ − 1| per
  kinase, 0 ≤ α ≤ 1, and β within its bounds. Violations are logged; `constraint_residuals.png` shows the residuals
  against the tolerance.
- **Residual summary**: min, max and mean of the residuals (observed minus estimated) and of their time gradient,
  logged as a LaTeX table.
- **Observed-value summary**: min, max and mean of the observed values, overall and per site; the sites with an
  observed value of at least 0.75; `observed_range.png` shows the range per protein.

The module is `kinopt.optimality.checks`. The KKT conditions of the selected solution are computed by
`kinopt.optimality.kkt_diagnostics` ([issue #8](https://github.com/bibymaths/KinOpt/issues/8)): stationarity,
primal and dual feasibility and complementary slackness, with SLSQP's multipliers when available (else estimated),
written to the workbook sheets "KKT" and "KKT Multipliers" and to the run bundle. `kinopt.optimality.KKT`, the
module's name until 0.9.x and a deprecated alias in 0.10, is removed in 0.11.0.
