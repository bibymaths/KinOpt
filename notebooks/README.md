# KinOpt local tutorial notebooks

Run these notebooks from the repository root. They use the Pixi environment declared in `pixi.toml` and only write tutorial artifacts under `notebooks/outputs/`.

## Order

1. `00_overview.ipynb` - workflow map and concepts.
2. `01_toy_dataset_format.ipynb` - toy CSV schema and raw plots.
3. `02_load_and_validate_data.ipynb` - KinOpt local data structures.
4. `03_preprocessing_and_mapping.ipynb` - cleanup, scaling, and mapping checks.
5. `04_parameter_layout_alpha_beta.ipynb` - alpha/beta parameter ordering, bounds, and constraints.
6. `05_local_objective_and_prediction.ipynb` - objective function and predicted phosphorylation.
7. `06_local_optimization_run.ipynb` - small CPU local optimization run.
8. `07_fit_metrics_and_diagnostics.ipynb` - fit metrics and residual plots.
9. `08_kkt_and_feasibility_analysis.ipynb` - feasibility and KKT-style diagnostics.
10. `09_end_to_end_reproducible_pipeline.ipynb` - compact end-to-end workflow.
11. `10_library_api_and_run_bundle.ipynb` - the library API (`kinopt.api`), the run bundle and the network readout,
    on the synthetic example (`kinopt.examples`).

The documentation site renders every notebook as a tutorial page: `pixi run -e docs docs-build` executes them in a
temporary copy of the repository (`tools/build_tutorials.py`) and fails if a cell raises.

## Running

Start Jupyter from the repository root with the Pixi environment you normally use for development, for example:

```bash
~/.pixi/bin/pixi run -e dev jupyter lab
```

If `pixi` is on your `PATH`, `pixi run -e dev ...` is equivalent.

## Data and outputs

Toy data live in `notebooks/data/`. Generated tutorial outputs are written to `notebooks/outputs/`. The notebooks do not edit `config.toml` and do not write into production `data/` or `results/` directories.
