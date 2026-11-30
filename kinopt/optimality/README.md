# kinopt.optimality

Checks of a KinOpt results workbook, run at the end of every `kinopt.local` run (`post_optimization_results`).

- **Constraint check**, within a tolerance (default `CONSTRAINT_TOL = 1e-10`): |Σα − 1| per site, |Σβ − 1| per
  kinase, 0 ≤ α ≤ 1, and β within its bounds. Violations are logged; `constraint_residuals.png` shows the residuals
  against the tolerance.
- **Residual summary**: min, max and mean of the residuals (observed minus estimated) and of their time gradient,
  logged as a LaTeX table.
- **Observed-value summary**: min, max and mean of the observed values, overall and per site; the sites with an
  observed value of at least 0.75; `observed_range.png` shows the range per protein.

The module file keeps its historical name, `KKT.py`, but no KKT conditions or sensitivities are computed
([issue #8](https://github.com/bibymaths/KinOpt/issues/8)).
