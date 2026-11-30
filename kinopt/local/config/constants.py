"""Paths, defaults and command-line arguments for kinopt.local.

Values are read once at import from the ``[kinopt]`` table of config.toml merged with
``[kinopt.modes.local]`` (via ``config_loader.load``).
Importing the module reads config.toml and creates nothing; `ensure_output_dirs()` creates the results and log
folders when a run starts.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from config_loader import load
from kinopt.local.opt.methods import METHOD_ALIASES, METHODS

_CFG = load("local", "kinopt")
_PATHS = _CFG.get("_paths", {}) or {}
PROJECT_ROOT = Path(_CFG["_root"])

DATA_DIR = PROJECT_ROOT / _PATHS.get("data_dir", "data")
OUT_DIR = PROJECT_ROOT / _PATHS.get("results_dir", "results")
LOG_DIR = PROJECT_ROOT / _PATHS.get("logs_dir", "results/logs")
ODE_DATA_DIR = PROJECT_ROOT / _PATHS.get("ode_data_dir", "data/ode")



def ensure_output_dirs():
    """Create the results and log folders of a run.

    Called by ``main()`` when a run starts; importing this module creates nothing.
    """
    for d in (OUT_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)


INPUT1 = DATA_DIR / _CFG.get("input1", "input1.csv")
INPUT2 = DATA_DIR / _CFG.get("input2", "input2.csv")

OUT_FILE = OUT_DIR / _CFG.get("out_file", "kinopt_results.xlsx")

START_SEED = int(_CFG.get("start_seed", 20260115))
# Multistart settings; optional config keys, defaults are the previous hard-coded values
N_STARTS = int(_CFG.get("n_starts", 10))
JITTER_SCALE = float(_CFG.get("jitter_scale", 0.20))

TIME_POINTS = np.asarray(
    _CFG.get(
        "time_points",
        [0.0, 0.5, 0.75, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0],
    ),
    dtype=float,
)


def parse_args():
    """Parse the kinopt.local command-line arguments.

    Defaults come from config.toml (``[kinopt]`` merged with ``[kinopt.modes.local]``).

    Returns:
        tuple: ``(lower_bound, upper_bound, loss_type, estimate_missing, scaling_method, split_point,
        seg_points, method, copy_to_ode_data_dir)``. ``lower_bound`` and ``upper_bound`` are the beta
        bounds; ``estimate_missing`` is a bool; ``seg_points`` is a list of ints for ``segmented``
        scaling and ``None`` otherwise; ``copy_to_ode_data_dir`` is a bool.
    """
    parser = argparse.ArgumentParser(
        description="KinOpt: fit the kinase weights (alpha) and kinase-site weights (beta) to phosphosite time series. "
                    "Defaults come from config.toml."
    )

    parser.add_argument("--lower_bound", type=float, default=float(_CFG.get("lower_bound", -4.0)))
    parser.add_argument("--upper_bound", type=float, default=float(_CFG.get("upper_bound", 4.0)))

    parser.add_argument(
        "--loss_type",
        type=str,
        choices=["base", "weighted", "softl1", "cauchy", "arctan"],
        default=str(_CFG.get("loss_type", "weighted")),
        help="Loss function to use.",
    )

    parser.add_argument(
        "--estimate_missing_kinases",
        type=str,
        choices=["yes", "no"],
        default="yes" if bool(_CFG.get("estimate_missing_kinases", True)) else "no",
        help="Estimate missing kinase-psite values?",
    )

    parser.add_argument(
        "--scaling_method",
        type=str,
        choices=["min_max", "log", "temporal", "segmented", "slope", "cumulative", "none"],
        default=str(_CFG.get("scaling_method", "none")),
        help="Scaling method for time-series data.",
    )

    parser.add_argument("--split_point", type=int, default=int(_CFG.get("split_point", 9)))

    # Keep CLI format intact but allow TOML list as the default
    default_seg = _CFG.get("segment_points", [0, 3, 6, 9, 14])
    default_seg_str = ",".join(str(int(x)) for x in default_seg)

    parser.add_argument(
        "--segment_points",
        type=str,
        default=default_seg_str,
        help="Comma-separated segment points for segmented scaling.",
    )

    parser.add_argument(
        "--method",
        type=str,
        choices=list(METHODS) + list(METHOD_ALIASES),
        default=str(_CFG.get("method", "scipy-slsqp")),
        help="Optimization method: scipy-slsqp keeps the constraints exactly; the others are approximate "
             "(penalty).",
    )

    parser.add_argument(
        "--copy_to_ode_data_dir",
        action="store_true",
        help="Also copy the results workbook into paths.ode_data_dir (may overwrite the workbook there).",
    )

    args = parser.parse_args()
    # argparse does not check defaults against `choices`, so check the value from config.toml here.
    if args.method not in METHODS and args.method not in METHOD_ALIASES:
        parser.error(f"method {args.method!r} (config.toml) is not supported; choose from {', '.join(METHODS)}")

    estimate_missing = args.estimate_missing_kinases == "yes"
    seg_points = list(map(int, args.segment_points.split(","))) if args.scaling_method == "segmented" else None

    return (
        args.lower_bound,
        args.upper_bound,
        args.loss_type,
        estimate_missing,
        args.scaling_method,
        args.split_point,
        seg_points,
        args.method,
        args.copy_to_ode_data_dir,
    )
