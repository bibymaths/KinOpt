"""Command-line entry point of kinopt.local (``python -m kinopt.local``, the ``kinopt-local`` command).

Reads config.toml, applies the command-line options (``--lower_bound``, ``--method``, ``--prediction_transform``,
... with underscores, as before) and runs the fit with ``kinopt.api.run``, the same function the ``kinopt run``
command, the GUI and library users call.
"""
from kinopt.local.config.constants import parse_args_namespace


def main(argv=None):
    """Run the local kinase-weight fit with the settings of config.toml and the command line.

    Args:
        argv (list[str] | None): Arguments (default: ``sys.argv[1:]``).

    Returns:
        kinopt.api.RunResult: Summary of the run.
    """
    # Arguments first: --help (or an invalid option) exits before any input is read or folder created.
    args = parse_args_namespace(argv)
    from kinopt import api
    from kinopt.local.config import constants

    config = api.load_config(
        constants.PROJECT_ROOT / "config.toml",
        lower_bound=args.lower_bound, upper_bound=args.upper_bound, loss_type=args.loss_type,
        estimate_missing_kinases=args.estimate_missing_kinases == "yes", scaling_method=args.scaling_method,
        split_point=args.split_point, segment_points=[int(p) for p in args.segment_points.split(",")],
        method=args.method, prediction_transform=args.prediction_transform,
        copy_to_ode_data_dir=constants.ODE_DATA_DIR if args.copy_to_ode_data_dir else None,
    )
    result = api.run(config)
    for fpath in [config.results_dir / "report.html"]:
        if fpath.exists():
            print(fpath.as_uri())
    return result


if __name__ == "__main__":
    main()
