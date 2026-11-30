"""Helpers for the kinopt.local exporters."""
from collections import defaultdict


def build_genes_data(P_initial, P_init_dense, P_estimated, residuals):
    """Group the per-site observed, estimated and residual series by gene.

    Row ``i`` of the arrays belongs to the ``i``-th key of ``P_initial``.

    Args:
        P_initial (dict): Site data keyed by ``(gene, psite)``, in row order.
        P_init_dense (ndarray): Observed series, shape (n_sites, n_time).
        P_estimated (ndarray): Estimated series, shape (n_sites, n_time).
        residuals (ndarray): Observed minus estimated, shape (n_sites, n_time).

    Returns:
        defaultdict: Maps each gene to a dict with lists ``"psites"``, ``"observed"``, ``"estimated"`` and
        ``"residuals"`` (one entry per site of that gene, the series as 1-D arrays).
    """
    genes_data = defaultdict(lambda: {"psites": [], "observed": [], "estimated": [], "residuals": []})

    keys = list(P_initial.keys())

    for i, key in enumerate(keys):
        gene, psite = key
        genes_data[gene]["psites"].append(psite)
        genes_data[gene]["observed"].append(P_init_dense[i, :])
        genes_data[gene]["estimated"].append(P_estimated[i, :])
        genes_data[gene]["residuals"].append(residuals[i, :])

    return genes_data
