"""Post-fit network analysis of a KinOpt result: tidy tables for kinase activities, contributions, knockouts,
dominance, load, bound pressure and curve similarity.

Ported from KinOpt 0.10's Streamlit app (``app/kinopt.py``) and its scripts ``kinopt_network_readout.py`` and
``curve_similarity.py`` (all removed in 0.11.0), without plotting. ``FIGURES.md`` maps every former figure and CSV to
the function that now returns its data.
"""

from kinopt.analysis.network import (
    DEFAULT_TIME_POINTS,
    apply_transform,
    auc,
    bound_pressure,
    contributions,
    control_dag,
    edge_load,
    kinase_activity,
    kinase_activity_summary,
    kinase_load,
    kinase_site_detail,
    knockout_matrix,
    knockouts,
    network_edges,
    network_nodes,
    observed_vs_reconstructed,
    reconstruction,
    target_dominance,
    target_fragility,
    time_windows,
)
from kinopt.analysis.readout import RunData, analysis_tables, load_run, network_readout
from kinopt.analysis.similarity import curve_similarity, frechet_distance

__all__ = [
    "RunData",
    "analysis_tables",
    "load_run",
    "network_readout",
    "DEFAULT_TIME_POINTS",
    "apply_transform",
    "auc",
    "bound_pressure",
    "contributions",
    "control_dag",
    "curve_similarity",
    "edge_load",
    "frechet_distance",
    "kinase_activity",
    "kinase_activity_summary",
    "kinase_load",
    "kinase_site_detail",
    "knockout_matrix",
    "knockouts",
    "network_edges",
    "network_nodes",
    "observed_vs_reconstructed",
    "reconstruction",
    "target_dominance",
    "target_fragility",
    "time_windows",
]
