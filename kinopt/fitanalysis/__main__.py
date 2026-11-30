"""Run the post-fit analysis on an existing results folder: `python -m kinopt.fitanalysis`.

Reads the results workbook `OUT_FILE` (at the top of `results_dir` in config.toml) and writes the analysis plots
and tables to `OUT_DIR`; the Pixi task is `kinopt-fitanalysis`.
"""
from kinopt.fitanalysis.performance import optimization_performance

if __name__ == "__main__":
    optimization_performance()
