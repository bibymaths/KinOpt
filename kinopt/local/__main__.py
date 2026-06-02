import shutil
from functools import partial

from kinopt.local.config.constants import parse_args, OUT_DIR, OUT_FILE, ODE_DATA_DIR
from kinopt.local.config.helpers import location
from kinopt.local.exporter.plotout import export_outcomes_to_csv, plot_multistart_summary_runtime_overlay
from kinopt.local.exporter.sheetutils import output_results, export_params_npz
from kinopt.local.opt.optrun import multistart_run_optimization
from kinopt.local.optcon.construct import check_kinases
from kinopt.local.utils.iodata import load_and_scale_data, organize_output_files, create_report
from kinopt.local.objfn import objective_wrapper
from kinopt.local.optcon import (build_K_data, build_constraints, build_P_initial, init_parameters,
                                 compute_time_weights, precompute_mappings, convert_to_sparse,
                                 phosphosite_regulator_mode)
from kinopt.local.utils.params import compute_metrics, extract_parameters
from kinopt.local.config.logconf import setup_logger
from kinopt.optimality.KKT import post_optimization_results
from kinopt.fitanalysis import optimization_performance

logger = setup_logger()


def main():
    """
    Main function to run the local optimization for kinase phosphorylation time series data.
    """

    # Set up logging.
    logger.info('[Local Optimization] Started - Kinase Phosphorylation Time Series')

    # Check for the missing kinases in the input files.
    # From the input2.csv file, it checks if the kinases are present in the input1.csv file.
    check_kinases()

    # Parse arguments.
    lb, ub, loss_type, estimate_missing, scaling_method, split_point, seg_points, opt_method = parse_args()

    # Load and scale data.
    full_df, interact_df, _, regulator_mode = load_and_scale_data(estimate_missing, scaling_method, split_point, seg_points)
    learn_beta = regulator_mode == phosphosite_regulator_mode
    logger.info(f"[Local Optimization] Regulator mode inferred from input 1: {regulator_mode}")

    # Build protein group data matrix.
    P_initial, P_array = build_P_initial(full_df, interact_df, regulator_mode=regulator_mode)

    # Build kinase data matrix.
    K_index, K_array, beta_counts = build_K_data(full_df, interact_df, estimate_missing, regulator_mode=regulator_mode)

    # Convert kinase matrix to sparse format.
    K_sparse, K_data, K_indices, K_indptr = convert_to_sparse(K_array)

    # Precompute mappings for optimization.
    (unique_kinases, gene_kinase_counts, gene_alpha_starts, gene_kinase_idx, total_alpha,
     kinase_beta_counts, kinase_beta_starts) = precompute_mappings(P_initial, K_index)

    # Initialize parameters initial values.
    params_initial, bounds = init_parameters(
        total_alpha, lb, ub, kinase_beta_counts, learn_beta=learn_beta, gene_kinase_counts=gene_kinase_counts
    )

    fixed_beta_values = None
    beta_status = None
    if not learn_beta:
        fixed_beta_values = []
        for count in kinase_beta_counts:
            count = int(count)
            if count <= 0:
                raise ValueError("Scenario B requires beta site sets for fixed uniform beta output.")
            fixed_beta_values.extend([1.0 / count] * count)
        beta_status = "fixed_uniform"

    # Compute time weights.
    t_max, P_init_dense, time_weights = compute_time_weights(P_array, loss_type)

    # Build constraints.
    constraints = build_constraints(opt_method, gene_kinase_counts, unique_kinases, total_alpha, kinase_beta_counts,
                                    len(params_initial), learn_beta=learn_beta)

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
        loss_type=loss_type,
        fixed_beta_values=fixed_beta_values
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
        n_starts=10,  # adjust; 16–64 typical
        n_jobs=-1,  # all cores
        base_seed=20260115,  # reproducible
        init_strategy="hybrid",
        jitter_scale=0.20,  # conservative perturbation
        prefer_feasible=True,
        logger=logger
    )

    # Save outcomes
    export_outcomes_to_csv(
        outcomes,
        OUT_DIR / "multistart_summary.csv"
    )

    # Save optimized parameters for each start
    export_params_npz(outcomes, OUT_DIR / "multistart_params.npz")

    # Save runtime vs objective function value plot
    plot_multistart_summary_runtime_overlay(
        OUT_DIR / "multistart_summary.csv",
        out_path=OUT_DIR / "multistart_fun_vs_rank_runtime.png",
        figsize=(8, 8),
    )

    # Extract optimized parameters.
    alpha_values, beta_values = extract_parameters(
        P_initial, gene_kinase_counts, total_alpha, unique_kinases, K_index, optimized_params,
        fixed_beta_values=fixed_beta_values, beta_status=beta_status
    )
    # Compute metrics.
    P_estimated, residuals, mse, rmse, mae, mape, r_squared = compute_metrics(optimized_params, P_init_dense, t_max,
                                                                              gene_alpha_starts, gene_kinase_counts,
                                                                              gene_kinase_idx,
                                                                              total_alpha, kinase_beta_starts,
                                                                              kinase_beta_counts,
                                                                              K_data, K_indices, K_indptr,
                                                                              fixed_beta_values=fixed_beta_values)

    # Output results.
    output_results(P_initial, P_init_dense, P_estimated, residuals, alpha_values, beta_values,
                   result, mse, rmse, mae, mape, r_squared)

    # Copy output file to ODE data directory.
    shutil.copy(OUT_FILE, ODE_DATA_DIR / OUT_FILE.name)

    # Analyze optimization performance.
    post_optimization_results()
    optimization_performance()

    # Organize output files and create a report.
    organize_output_files(OUT_DIR)
    create_report(OUT_DIR)

    logger.info(f'Report & Results {location(str(OUT_DIR))}')

    # Click to open the report in a web browser.
    for fpath in [OUT_DIR / 'report.html']:
        logger.info(f"{fpath.as_uri()}")


if __name__ == "__main__":
    main()
