import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def _as_int_array(x):
    """Return metadata/index arrays as host NumPy integers for Python indexing."""
    return np.asarray(x, dtype=np.int64)


def _objective(params, P_init, t_max, n,
               gene_alpha_starts, gene_kinase_counts, gene_kinase_idx,
               total_alpha, kinase_beta_starts, kinase_beta_counts,
               K_data, K_indices, K_indptr,
               time_weights, loss_flag, fixed_beta_values=None):
    """
    Objective function for optimization.

    This is the JAX equivalent of the previous Numba implementation. The
    signature, return value, and numerical logic are preserved, but all
    differentiable arithmetic now uses ``jax.numpy`` so JAXopt can trace the
    objective.

    Args:
        params: Parameters for the optimization.
        P_init: Initial phosphorylation data.
        t_max: Maximum time points.
        n: Number of genes.
        gene_alpha_starts: Starting indices for gene alpha values.
        gene_kinase_counts: Counts of kinases for each gene.
        gene_kinase_idx: Indices of kinases for each gene.
        total_alpha: Total number of alpha parameters.
        kinase_beta_starts: Starting indices of beta rows per kinase.
        kinase_beta_counts: Counts of beta rows per kinase.
        K_data, K_indices, K_indptr: CSR sparse matrix representation.
        time_weights: Weights for time points.
        loss_flag: Integer loss selector.

    Returns:
        loss_val: Computed scalar loss value.
    """
    params = jnp.asarray(params, dtype=jnp.float64)
    P_init = jnp.asarray(P_init, dtype=jnp.float64)
    K_data = jnp.asarray(K_data, dtype=jnp.float64)
    time_weights = jnp.asarray(time_weights, dtype=jnp.float64)
    fixed_beta_values = None if fixed_beta_values is None else jnp.asarray(fixed_beta_values, dtype=jnp.float64)

    t_max = int(t_max)
    n = int(n)
    total_alpha = int(total_alpha)
    loss_flag = int(loss_flag)

    gene_alpha_starts_np = _as_int_array(gene_alpha_starts)
    gene_kinase_counts_np = _as_int_array(gene_kinase_counts)
    gene_kinase_idx_np = _as_int_array(gene_kinase_idx)
    kinase_beta_starts_np = _as_int_array(kinase_beta_starts)
    kinase_beta_counts_np = _as_int_array(kinase_beta_counts)
    K_indices_np = _as_int_array(K_indices)
    K_indptr_np = _as_int_array(K_indptr)

    n_gene = int(P_init.shape[0])
    n_kinase = int(kinase_beta_starts_np.shape[0])

    # M: kinase x time
    M = jnp.zeros((n_kinase, t_max), dtype=jnp.float64)

    for k in range(n_kinase):
        start = int(kinase_beta_starts_np[k])
        count = int(kinase_beta_counts_np[k])

        for r in range(count):
            global_row = start + r
            beta_val = fixed_beta_values[global_row] if fixed_beta_values is not None else params[total_alpha + global_row]

            row_start = int(K_indptr_np[global_row])
            row_end = int(K_indptr_np[global_row + 1])

            if row_end > row_start:
                cols = K_indices_np[row_start:row_end]
                vals = K_data[row_start:row_end]
                M = M.at[k, cols].add(beta_val * vals)

    # pred: gene x time
    pred = jnp.zeros((n_gene, t_max), dtype=jnp.float64)

    for i in range(n_gene):
        start_alpha = int(gene_alpha_starts_np[i])
        count = int(gene_kinase_counts_np[i])

        for j in range(count):
            alpha_global_idx = start_alpha + j
            alpha_val = params[alpha_global_idx]
            kinase_idx = int(gene_kinase_idx_np[alpha_global_idx])
            pred = pred.at[i, :].add(alpha_val * M[kinase_idx, :])

    # Preserve previous clipping behavior in _objective.
    pred = jnp.clip(pred, 0.0, None)

    diff = P_init[:, :t_max] - pred

    if loss_flag == 0:
        loss_val = jnp.sum(diff * diff)
        return loss_val / n

    if loss_flag == 1:
        weighted = time_weights[:t_max][None, :] * diff * diff
        # Previous implementation accumulated time weights once per gene.
        total_weight = jnp.sum(time_weights[:t_max]) * n_gene
        return jnp.sum(weighted) / total_weight

    if loss_flag == 2:
        loss_val = jnp.sum(2.0 * (jnp.sqrt(1.0 + 0.5 * diff * diff) - 1.0))
        return loss_val / n

    if loss_flag == 3:
        loss_val = jnp.sum(jnp.log(1.0 + 0.5 * diff * diff))
        return loss_val / n

    if loss_flag == 4:
        loss_val = jnp.sum(jnp.arctan(diff * diff))
        return loss_val / n

    # Defensive fallback: keep historical default behavior.
    loss_val = jnp.sum(diff * diff)
    return loss_val / n


def _estimated_series(params, t_max, n, gene_alpha_starts, gene_kinase_counts, gene_kinase_idx,
                      total_alpha, kinase_beta_starts, kinase_beta_counts,
                      K_data, K_indices, K_indptr, fixed_beta_values=None):
    """
    Compute the estimated series based on the parameters and sparse kinase data.

    This is the JAX equivalent of the previous Numba implementation. The
    signature, return value, and prediction logic are preserved.
    """
    params = jnp.asarray(params, dtype=jnp.float64)
    K_data = jnp.asarray(K_data, dtype=jnp.float64)
    fixed_beta_values = None if fixed_beta_values is None else jnp.asarray(fixed_beta_values, dtype=jnp.float64)

    t_max = int(t_max)
    n = int(n)
    total_alpha = int(total_alpha)

    gene_alpha_starts_np = _as_int_array(gene_alpha_starts)
    gene_kinase_counts_np = _as_int_array(gene_kinase_counts)
    gene_kinase_idx_np = _as_int_array(gene_kinase_idx)
    kinase_beta_starts_np = _as_int_array(kinase_beta_starts)
    kinase_beta_counts_np = _as_int_array(kinase_beta_counts)
    K_indices_np = _as_int_array(K_indices)
    K_indptr_np = _as_int_array(K_indptr)

    n_gene = n
    n_kinase = int(kinase_beta_starts_np.shape[0])

    M = jnp.zeros((n_kinase, t_max), dtype=jnp.float64)

    for k in range(n_kinase):
        start = int(kinase_beta_starts_np[k])
        count = int(kinase_beta_counts_np[k])

        for r in range(count):
            global_row = start + r
            beta_val = fixed_beta_values[global_row] if fixed_beta_values is not None else params[total_alpha + global_row]

            row_start = int(K_indptr_np[global_row])
            row_end = int(K_indptr_np[global_row + 1])

            if row_end > row_start:
                cols = K_indices_np[row_start:row_end]
                vals = K_data[row_start:row_end]
                M = M.at[k, cols].add(beta_val * vals)

    pred = jnp.zeros((n_gene, t_max), dtype=jnp.float64)

    for i in range(n_gene):
        start_alpha = int(gene_alpha_starts_np[i])
        count = int(gene_kinase_counts_np[i])

        for j in range(count):
            alpha_global_idx = start_alpha + j
            alpha_val = params[alpha_global_idx]
            kinase_idx = int(gene_kinase_idx_np[alpha_global_idx])
            pred = pred.at[i, :].add(alpha_val * M[kinase_idx, :])

    pred = jnp.clip(pred, 0.0, None)

    return pred


def _objective_wrapper(params, P_init_dense, t_max, gene_alpha_starts, gene_kinase_counts,
                       gene_kinase_idx, total_alpha, kinase_beta_starts, kinase_beta_counts,
                       K_data, K_indices, K_indptr, time_weights, loss_type, fixed_beta_values=None):
    """
    Wrapper function for the objective function.

    Args:
        params: Parameters for the optimization.
        P_init_dense: Dense matrix of initial phosphorylation data.
        t_max: Maximum time points.
        gene_alpha_starts: Starting indices for gene alpha values.
        gene_kinase_counts: Counts of kinases for each gene.
        gene_kinase_idx: Indices of kinases for each gene.
        total_alpha: Total number of alpha parameters.
        kinase_beta_starts: Starting indices for kinase beta values.
        kinase_beta_counts: Counts of beta values for each kinase.
        K_data, K_indices, K_indptr: Sparse matrix representation of the data.
        time_weights: Weights for time points (if applicable).
        loss_type: Type of loss function to use.

    Returns:
        loss_val: Computed loss value based on the selected loss function.
    """
    mapping = {"base": 0, "weighted": 1, "softl1": 2, "cauchy": 3, "arctan": 4}
    flag = mapping.get(loss_type, 0)
    return _objective(params, P_init_dense, t_max, P_init_dense.shape[0],
                      gene_alpha_starts, gene_kinase_counts, gene_kinase_idx,
                      total_alpha, kinase_beta_starts, kinase_beta_counts,
                      K_data, K_indices, K_indptr, time_weights, flag, fixed_beta_values=fixed_beta_values)
