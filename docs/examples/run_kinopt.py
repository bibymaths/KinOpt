#!/usr/bin/env python3
"""Fit KinOpt to two CSV files and write the results, a run bundle and the network readout.

Usage:
    python run_kinopt.py                                    # the synthetic example shipped with KinOpt
    python run_kinopt.py --input1 input1.csv --input2 input2.csv --out results --n-starts 64

Needs KinOpt 0.11 or later (``pip install kinopt``). Every setting not given here has the default of
``kinopt.api.RunConfig`` (the defaults of config.toml); no config.toml is needed.
"""
import argparse
from pathlib import Path

from kinopt import api
from kinopt.analysis import network_readout
from kinopt.bundle import check_bundle
from kinopt.examples import example_inputs


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input1", type=Path, default=None, help="time series CSV (default: the synthetic example)")
    p.add_argument("--input2", type=Path, default=None, help="interactions CSV (default: the synthetic example)")
    p.add_argument("--out", type=Path, default=Path("kinopt_results"), help="results folder")
    p.add_argument("--n-starts", type=int, default=4, help="multistart starts (KinOpt's default is 64)")
    p.add_argument("--prediction-transform", choices=["clip", "none", "softplus"], default="clip")
    p.add_argument("--plots", action="store_true", help="also draw the per-gene plots")
    args = p.parse_args()
    if args.input1 is None or args.input2 is None:
        example = example_inputs(args.out / "example_inputs")  # generated, not real data
        args.input1, args.input2 = example["input1"], example["input2"]

    config = api.RunConfig(input1=args.input1, input2=args.input2, results_dir=args.out, n_starts=args.n_starts,
                           prediction_transform=args.prediction_transform, plots=args.plots, fit_analysis=args.plots)

    report = api.validate_inputs(config.input1, config.input2)
    for row in report.checks.itertuples():
        print(f"[{row.status}] {row.check} {row.detail}")
    if not report.ok:
        raise SystemExit("the inputs do not pass the checks")

    result = api.run(config, progress=lambda done, total, o: print(f"  start {done}/{total} finished"))
    print(f"best objective {result.best_objective:.8g} (start {result.selected_start})")
    print(result.kkt.conditions.to_string(index=False))

    readout = args.out / "readout"
    readout.mkdir(exist_ok=True)
    for name, table in network_readout(args.out).items():
        table.to_csv(readout / f"{name}.csv", index=False)

    check = check_bundle(result.bundle)
    print(f"workbook {result.workbook}")
    print(f"run bundle {result.bundle} ({'valid' if check.ok else 'INVALID'})")
    print(f"readout tables in {readout}")


if __name__ == "__main__":
    main()
