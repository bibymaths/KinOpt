import numpy as np
from kinopt.local.objfn import estimated_series


def extract_parameters(P_initial, gene_kinase_counts, total_alpha, unique_kinases, K_index, optimized_params,
                       fixed_beta_values=None, beta_status=None):
    """
    Extracts the alpha and beta parameters from the optimized parameters.

    :param P_initial:
    :param gene_kinase_counts:
    :param total_alpha:
    :param unique_kinases:
    :param K_index:
    :param optimized_params:
    :return: Alpha and beta values as dictionaries
    """
    alpha_values = {}
    alpha_start = 0
    for key, count in zip(P_initial.keys(), gene_kinase_counts):
        kinases = P_initial[key]['Kinases']
        alpha_values[key] = dict(zip(kinases, optimized_params[alpha_start:alpha_start + count]))
        alpha_start += count
    beta_values = {}
    beta_start = total_alpha
    fixed_beta_values = None if fixed_beta_values is None else np.asarray(fixed_beta_values, dtype=float)
    fixed_idx = 0
    for kinase in unique_kinases:
        for (psite, _) in K_index[kinase]:
            if fixed_beta_values is None:
                value = optimized_params[beta_start]
                beta_start += 1
            else:
                value = fixed_beta_values[fixed_idx]
                fixed_idx += 1
            beta_values[(kinase, psite)] = {"beta": float(value), "beta_status": beta_status} if beta_status else float(value)
    return alpha_values, beta_values


def compute_metrics(optimized_params, P_init_dense, t_max, gene_alpha_starts, gene_kinase_counts,
                    gene_kinase_idx, total_alpha, kinase_beta_starts, kinase_beta_counts,
                    K_data, K_indices, K_indptr, fixed_beta_values=None):
    P_est = estimated_series(
        optimized_params, t_max, P_init_dense.shape[0],
        gene_alpha_starts, gene_kinase_counts, gene_kinase_idx,
        total_alpha, kinase_beta_starts, kinase_beta_counts,
        K_data, K_indices, K_indptr, fixed_beta_values=fixed_beta_values
    )

    P_est = np.asarray(P_est, dtype=float)
    P_est = np.clip(P_est, 0.0, None)

    residuals = P_init_dense - P_est

    sse = np.sum(residuals ** 2)
    mse = sse / P_init_dense.size
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(residuals))

    denom = np.where(np.abs(P_init_dense) < 1e-12, np.nan, P_init_dense)
    mape = np.nanmean(np.abs(residuals / denom)) * 100

    ss_tot = np.sum((P_init_dense - np.mean(P_init_dense)) ** 2)
    r_squared = np.nan if ss_tot <= 1e-12 else 1 - (sse / ss_tot)

    return P_est, residuals, mse, rmse, mae, mape, r_squared
