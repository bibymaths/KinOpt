"""Command-line entry point of kinopt.local (``python -m kinopt.local``)."""

from functools import partial

from kinopt.local.config.constants import (ensure_output_dirs, parse_args, OUT_DIR, OUT_FILE, ODE_DATA_DIR,
                                            START_SEED, N_STARTS, JITTER_SCALE)
from kinopt.local.config.helpers import location
from kinopt.local.exporter.plotout import export_outcomes_to_csv, plot_multistart_summary_runtime_overlay
from kinopt.local.exporter.sheetutils import output_results, export_params_npz
from kinopt.local.opt.optrun import multistart_run_optimization
from kinopt.local.optcon.construct import check_kinases
from kinopt.local.utils.iodata import (load_and_scale_data, organize_output_files, create_report,
                                       copy_workbook_to_ode_data_dir)
from kinopt.local.objfn import objective_wrapper
from kinopt.local.optcon import (build_K_data, build_constraints, build_P_initial, init_parameters,
                                 compute_time_weights, precompute_mappings, convert_to_sparse)
from kinopt.local.utils.params import compute_metrics, extract_parameters
from kinopt.local.config.logconf import LazyLogger
from kinopt.optimality.checks import post_optimization_results
from kinopt.fitanalysis import optimization_performance

logger = LazyLogger()


def main():
    """Run the local kinase-weight fit end to end.

    Parses the command line, creates the output folders, checks the kinases of input2 against input1, loads
    and scales the data, builds the problem
    (site and kinase matrices, parameter mappings, starting values, bounds, time weights, constraints),
    runs the multistart optimization, and writes the multistart summary, parameter archive, results
    workbook, plots, KKT and fit analyses, and the HTML report to ``OUT_DIR``.
    """
    # Arguments first: --help (or an invalid option) exits before any input is read or folder created.
    (lb, ub, loss_type, estimate_missing, scaling_method, split_point, seg_points, opt_method,
     copy_to_ode_data_dir) = parse_args()

    ensure_output_dirs()
    logger.info('[Local Optimization] Started - Kinase Phosphorylation Time Series')

    # Log which input2 kinases have rows in input1.
    check_kinases()

    full_df, interact_df, _ = load_and_scale_data(estimate_missing, scaling_method, split_point, seg_points)

    # Observed site series, (n_sites, n_time).
    P_initial, P_array = build_P_initial(full_df, interact_df)

    # Kinase series (protein and site rows of each kinase), in _kinase_order.
    K_index, K_array, beta_counts = build_K_data(full_df, interact_df, estimate_missing)

    K_sparse, K_data, K_indices, K_indptr = convert_to_sparse(K_array)

    # Index maps into the flat parameter vector (alpha values, then beta values).
    (unique_kinases, gene_kinase_counts, gene_alpha_starts, gene_kinase_idx, total_alpha,
     kinase_beta_counts, kinase_beta_starts) = precompute_mappings(P_initial, K_index)

    params_initial, bounds = init_parameters(total_alpha, lb, ub, kinase_beta_counts, seed=START_SEED)
    logger.info(f"Starting values seeded with start_seed={START_SEED}")

    t_max, P_init_dense, time_weights = compute_time_weights(P_array, loss_type)

    # Sum-to-one constraints: one per site (alpha), one per kinase (beta).
    constraints = build_constraints(opt_method, gene_kinase_counts, unique_kinases, total_alpha, kinase_beta_counts,
                                    len(params_initial))

    # Deprecated single start
    # obj_fun = lambda p: objective_wrapper(p, P_init_dense, t_max, gene_alpha_starts, gene_kinase_counts,
    #                                       gene_kinase_idx, total_alpha, kinase_beta_starts, kinase_beta_counts,
    #                                       K_data, K_indices, K_indptr, time_weights, loss_type)

    # Multistart optimization
    obj_fun = partial(
        objective_wrapper,
        P_init_dense=P_init_dense,
        t_max=t_max,
        gene_alpha_starts=gene_alpha_starts,
        gene_kinase_counts=gene_kinase_counts,
        gene_kinase_idx=gene_kinase_idx,
        total_alpha=total_alpha,
        kinase_beta_starts=kinase_beta_starts,
        kinase_beta_counts=kinase_beta_counts,
        K_data=K_data,
        K_indices=K_indices,
        K_indptr=K_indptr,
        time_weights=time_weights,
        loss_type=loss_type
    )

    # Deprecated single start
    # result, optimized_params = run_optimization(obj_fun, params_initial, opt_method, bounds, constraints)

    # Multistart optimization
    result, optimized_params, outcomes = multistart_run_optimization(
        obj_fun=obj_fun,
        params_initial=params_initial,
        opt_method=opt_method,
        bounds=bounds,
        constraints=constraints,
        n_starts=N_STARTS,  # config [kinopt] n_starts (default 10)
        n_jobs=-1,  # all cores
        base_seed=20260115,  # fixed; not read from config start_seed
        init_strategy="hybrid",
        jitter_scale=JITTER_SCALE,  # config [kinopt] jitter_scale (default 0.20)
        prefer_feasible=True,
        logger=logger
    )

    export_outcomes_to_csv(
        outcomes,
        OUT_DIR / "multistart_summary.csv"
    )

    export_params_npz(outcomes, OUT_DIR / "multistart_params.npz")

    plot_multistart_summary_runtime_overlay(
        OUT_DIR / "multistart_summary.csv",
        out_path=OUT_DIR / "multistart_fun_vs_rank_runtime.png",
        figsize=(8, 8),
    )

    alpha_values, beta_values = extract_parameters(P_initial, gene_kinase_counts, total_alpha, unique_kinases, K_index,
                                                   optimized_params)
    P_estimated, residuals, mse, rmse, mae, mape, r_squared = compute_metrics(optimized_params, P_init_dense, t_max,
                                                                              gene_alpha_starts, gene_kinase_counts,
                                                                              gene_kinase_idx,
                                                                              total_alpha, kinase_beta_starts,
                                                                              kinase_beta_counts,
                                                                              K_data, K_indices, K_indptr)

    output_results(P_initial, P_init_dense, P_estimated, residuals, alpha_values, beta_values,
                   result, mse, rmse, mae, mape, r_squared, loss_type=loss_type)

    # Copy output file to ODE data directory only when asked (--copy_to_ode_data_dir).
    copied = copy_workbook_to_ode_data_dir(OUT_FILE, ODE_DATA_DIR, copy_to_ode_data_dir)
    if copied:
        logger.info(f"Copied results workbook to {copied}")

    # Constraint checks (kinopt.optimality) and fit analysis (kinopt.fitanalysis) of the written workbook.
    post_optimization_results(beta_bounds=(lb, ub))
    optimization_performance()

    organize_output_files(OUT_DIR, genes={gene for gene, _ in P_initial}, keep={OUT_FILE.name})
    create_report(OUT_DIR)

    logger.info(f'Report & Results {location(str(OUT_DIR))}')

    # Log the report's file:// URI (clickable in most terminals).
    for fpath in [OUT_DIR / 'report.html']:
        logger.info(f"{fpath.as_uri()}")


if __name__ == "__main__":
    main()
