"""Parameter extraction and fit metrics for kinopt.local."""

import numpy as np
import pandas as pd

from kinopt.local.objfn import estimated_series
from kinopt.local.objfn.minfn import DEFAULT_PREDICTION_TRANSFORM


def extract_parameters(P_initial, gene_kinase_counts, total_alpha, unique_kinases, K_index, optimized_params):
    """Split the flat parameter vector into labelled alpha and beta values.

    The vector holds all alpha values first (site by site, kinases in the order listed for the site), then
    all beta values (kinase by kinase in ``unique_kinases`` order, rows in ``K_index`` order).

    Args:
        P_initial (dict): Site data keyed by ``(gene, psite)``; ``P_initial[key]['Kinases']`` lists the
            kinases of the site.
        gene_kinase_counts (ndarray): Number of kinases (alpha values) per site.
        total_alpha (int): Number of alpha values; the beta values start at this offset.
        unique_kinases (list): Kinases in the sorted order used for the beta offsets.
        K_index (dict): Maps a kinase to its list of ``(psite, series)`` rows from input1.
        optimized_params (ndarray): Flat parameter vector.

    Returns:
        tuple: ``(alpha_values, beta_values)``. ``alpha_values`` maps ``(gene, psite)`` to a dict
        ``{kinase: alpha}``; ``beta_values`` maps ``(kinase, psite)`` to beta, where ``psite`` is the
        Psite of the kinase's input1 row.
    """
    alpha_values = {}
    alpha_start = 0
    for key, count in zip(P_initial.keys(), gene_kinase_counts):
        kinases = P_initial[key]['Kinases']
        alpha_values[key] = dict(zip(kinases, optimized_params[alpha_start:alpha_start + count]))
        alpha_start += count
    beta_values = {}
    beta_start = total_alpha
    for kinase in unique_kinases:
        for (psite, _) in K_index[kinase]:
            beta_values[(kinase, psite)] = optimized_params[beta_start]
            beta_start += 1
    return alpha_values, beta_values


def compute_metrics(optimized_params, P_init_dense, t_max, gene_alpha_starts, gene_kinase_counts,
                    gene_kinase_idx, total_alpha, kinase_beta_starts, kinase_beta_counts,
                    K_data, K_indices, K_indptr, prediction_transform=DEFAULT_PREDICTION_TRANSFORM):
    """Compute the fitted series, residuals and error metrics for a parameter vector.

    Args:
        optimized_params (ndarray): Flat parameter vector (alpha values, then beta values).
        P_init_dense (ndarray): Observed site series, shape (n_sites, n_time).
        t_max (int): Number of time points.
        gene_alpha_starts (ndarray): Offset of each site's first alpha value.
        gene_kinase_counts (ndarray): Number of kinases per site.
        gene_kinase_idx (ndarray): Kinase index of each alpha value.
        total_alpha (int): Number of alpha values.
        kinase_beta_starts (ndarray): Offset of each kinase's first beta value (relative to ``total_alpha``).
        kinase_beta_counts (ndarray): Number of beta values (input1 rows) per kinase.
        K_data (ndarray): CSR data of the kinase series matrix.
        K_indices (ndarray): CSR column indices of the kinase series matrix.
        K_indptr (ndarray): CSR row pointers of the kinase series matrix.
        prediction_transform (str): Transform of the prediction (``"clip"``, ``"none"`` or ``"softplus"``), as
            in the objective.

    Returns:
        tuple: ``(P_est, residuals, mse, rmse, mae, mape, r_squared)``. ``P_est`` is the transformed
        prediction, shape (n_sites, n_time); ``residuals = P_init_dense - P_est``. MAPE is in percent
        and skips entries whose observed value is below 1e-12 in magnitude. R-squared is NaN when the
        observed data have (near) zero variance.
    """
    P_est = estimated_series(
        optimized_params, t_max, P_init_dense.shape[0],
        gene_alpha_starts, gene_kinase_counts, gene_kinase_idx,
        total_alpha, kinase_beta_starts, kinase_beta_counts,
        K_data, K_indices, K_indptr, prediction_transform=prediction_transform
    )

    P_est = np.asarray(P_est, dtype=float)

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


def prediction_check(sites, raw, logger=None):
    """Flag the sites whose summed prediction is negative at any time point.

    ``raw`` is the summed prediction ``sum_k alpha_ik * a_k(t)`` before the prediction transform. With the default
    transform ``"none"`` it is the fitted prediction itself; with ``"clip"`` its negative values are clipped to 0 in
    Estimated. Phosphorylation levels cannot be negative, so a flagged site should be inspected.

    Args:
        sites (list of tuple): ``(GeneID, Psite)`` of each row of ``raw`` (Psite None or NaN for a protein row).
        raw (array): Summed prediction, shape (n_sites, n_time).
        logger (logging.Logger | None): If given, a warning names the flagged sites.

    Returns:
        pandas.DataFrame: One row per site: ``Gene``, ``Psite``, ``min_prediction``, ``negative_points`` (time
        points with a negative prediction) and ``negative`` (bool).
    """
    raw = np.asarray(raw, dtype=float)
    neg = raw < 0
    table = pd.DataFrame({"Gene": [g for g, _ in sites], "Psite": [p for _, p in sites],
                          "min_prediction": raw.min(axis=1) if raw.size else np.zeros(len(sites)),
                          "negative_points": neg.sum(axis=1).astype(int), "negative": neg.any(axis=1)})
    flagged = table[table["negative"]]
    if logger is not None and len(flagged):
        names = ", ".join(f"{g} {p}" if isinstance(p, str) and p else str(g)
                          for g, p in zip(flagged["Gene"], flagged["Psite"]))
        logger.warning(f"Fitted prediction is negative at {int(flagged['negative_points'].sum())} time points of "
                       f"{len(flagged)} sites: {names} (see the workbook sheet 'Prediction Check')")
    return table
