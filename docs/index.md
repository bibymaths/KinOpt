---
hide:
  - toc
---

<img class="only-light hero-image" src="assets/images/16_9/light.png" alt="KinOpt overview - light mode">
<img class="only-dark hero-image" src="assets/images/16_9/dark.png" alt="KinOpt overview - dark mode">

# KinOpt Documentation

KinOpt estimates cumulative kinase effects on substrate phosphorylation from time-series phosphoproteomics data,
including the effect of a kinase's own phosphorylation (autophosphorylation) on its activity. This documentation
covers the Python modules in this repository:

- `kinopt/`
- `processing/`
- `config/`
- `config_loader.py`

KinOpt was split out of [PhosKinTime](https://github.com/bibymaths/phoskintime) (PhosKinTime v0.4.0:
[doi:10.5281/zenodo.15351017](https://doi.org/10.5281/zenodo.15351017)).

Cite KinOpt as [doi:10.5281/zenodo.24676890](https://doi.org/10.5281/zenodo.24676890) (all versions); release 0.10.0
is [doi:10.5281/zenodo.24676891](https://doi.org/10.5281/zenodo.24676891).

---

## Overview

KinOpt is organized around a kinase-phosphorylation optimization workflow:

1. Prepare input tables with `processing`.
2. Fit the kinase weights (α) and kinase-site weights (β) with `kinopt.local`.
3. Review fitted outputs with `kinopt.fitanalysis`.
4. Inspect feasibility and optimality diagnostics with `kinopt.optimality`.
5. Load runtime settings with `config.toml` through `config_loader.py`.

The model, the constraints and the solver options are described in
[Kinase Optimization](Documentation/kinopt/README.md).

---

## Package Areas

### `kinopt`

- `kinopt.local` runs the constrained optimization. The default method is SciPy SLSQP with the constraints and bounds
  as hard constraints (`scipy-slsqp`), with 64 starts. Penalty-based JAX/JAXopt methods are available as approximate
  options.
- `kinopt.fitanalysis` contains post-fit analysis helpers.
- `kinopt.optimality` checks the constraints of a results workbook and summarizes residuals and observed values.

The evolutionary submodule `kinopt.evol` was removed and is not part of KinOpt.

### `processing`

The `processing` package prepares raw data and maps optimization outputs to analysis-friendly tables:

- `processing.cleanup` for input cleanup and transformation.
- `processing.map` for result mapping and network table generation.

### `config`

- `config.cli` for the Typer command-line wrapper.
- `config.logconf` for logger setup.

### `config_loader.py`

`config_loader.py` loads `config.toml` and provides cached access to configuration sections and mode-specific
overrides.

---

## Installing and running KinOpt

From PyPI:

```bash
pip install kinopt
kinopt-local
```

Run it from a project folder that contains a `config.toml` (copy the template from the repository). From a clone
of the repository, in the project root:

```bash
pixi run kinopt-local
```

The equivalent direct Python entry points are:

```bash
PYTHONPATH=. python -m kinopt.local
```

The fit analysis (`kinopt.fitanalysis`) and the constraint check (`kinopt.optimality`) run at the end of each
`kinopt.local` run.

See the [Configuration Reference](Documentation/configuration.md) for settings and command-line options, and the
[API Reference](reference.md) for import-level documentation.
