"""Plots and CSV export for kinopt.local: per-gene fits, residual diagnostics and the multistart summary."""

import csv
from pathlib import Path

import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib as mpl
from matplotlib import pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.graphics.gofplots import qqplot

mpl.use("Agg")

from kinopt.local.config import constants


def format_timepoints(tp, tol=1e-9):
    """Format time points as tick labels: integers without decimals, other values with one decimal.

    Args:
        tp (array-like): Time points.
        tol (float): Absolute tolerance for treating a value as an integer.

    Returns:
        list[str]: One label per time point.
    """
    tp = np.asarray(tp)

    labels = []
    for x in tp:
        if np.isclose(x, np.round(x), atol=tol):
            labels.append(str(int(round(x))))
        else:
            labels.append(f"{x:.1f}")
    return labels


def plot_fits_for_gene(gene, gene_data, real_timepoints, out_dir=None):
    """Plot observed (dashed, markers) and estimated (solid) series for each site of a gene.

    The left panel shows the first 7 time points; the right panel shows all time points with x ticks from
    the 10th time point on. Saves ``OUT_DIR/<gene>_fit_.png``.

    Args:
        gene (str): Gene name.
        gene_data (dict): Entry of ``build_genes_data`` with ``"psites"``, ``"observed"`` and ``"estimated"``.
        real_timepoints (array-like): Time points in minutes.
        out_dir (str | Path | None): Folder for the output files; defaults to ``OUT_DIR`` from config.toml.
    """
    # matplotlib.colormaps works in all supported Matplotlib versions; matplotlib.cm.get_cmap was removed.
    out_dir = constants.OUT_DIR if out_dir is None else out_dir
    cmap = mpl.colormaps["Dark2"]

    colors = [cmap(i % 20) for i in range(len(gene_data["psites"]))]

    fig, axs = plt.subplots(1, 2, figsize=(16, 8), sharey=True)

    # Early time points (first 7)
    short_timepoints = real_timepoints[:7]
    for i, psite in enumerate(gene_data["psites"]):
        axs[0].plot(short_timepoints, gene_data["observed"][i][:7],
                    label=f"{psite}", marker='s', linestyle='--',
                    color=colors[i], alpha=0.5, markeredgecolor='black')
        axs[0].plot(short_timepoints, gene_data["estimated"][i][:7],
                    linestyle='-', linewidth=2, color=colors[i])
    axs[0].set_title(f"{gene}")
    axs[0].set_xlabel("Time (minutes)")
    axs[0].grid(True, alpha=0.2)
    axs[0].set_xticks(short_timepoints)
    axs[0].set_xticklabels(format_timepoints(short_timepoints))
    axs[0].legend(title="Residue_Position", bbox_to_anchor=(1.05, 1), loc='upper left')

    # All time points; ticks only from index 9 on
    xt = real_timepoints[9:]
    for i, psite in enumerate(gene_data["psites"]):
        axs[1].plot(real_timepoints, gene_data["observed"][i],
                    label=f"{psite}", marker='s', linestyle='--',
                    color=colors[i], alpha=0.5, markeredgecolor='black')
        axs[1].plot(real_timepoints, gene_data["estimated"][i],
                    linestyle='-', linewidth=2, color=colors[i])
    axs[1].set_title(f"{gene}")
    axs[1].set_xlabel("Time (minutes)")
    axs[1].set_ylabel("Phosphorylation Level (FC)")
    axs[1].grid(True, alpha=0.2)
    axs[1].set_xticks(real_timepoints[9:])
    axs[1].set_xticklabels(format_timepoints(xt))

    plt.tight_layout()
    filename = f"{out_dir}/{gene}_fit_.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()


def export_outcomes_to_csv(outcomes, csv_path):
    """Write one CSV row per multistart start, sorted by objective value.

    Columns: ``rank``, ``start_id``, ``seed``, ``fun``, ``delta_from_best``, ``success`` (0/1),
    ``constr_violation``, ``runtime_s``, ``param_l2_norm``, ``max_residual``, ``kkt_stationarity``,
    ``kkt_passed`` (0/1) and ``accepted`` (0/1: converged, residuals <= 1e-10, KKT passed).

    Args:
        outcomes (list): ``StartOutcome`` objects from ``multistart_run_optimization``.
        csv_path (str | Path): Output CSV path.
    """
    best_fun = min(o.fun for o in outcomes)

    rows = []
    for rank, o in enumerate(sorted(outcomes, key=lambda x: x.fun), start=1):
        rows.append({
            "rank": rank,
            "start_id": o.start_id,
            "seed": o.seed,
            "fun": o.fun,
            "delta_from_best": o.fun - best_fun,
            "success": int(o.success),
            "constr_violation": o.constr_violation,
            "runtime_s": o.runtime_s,
            "param_l2_norm": float(np.linalg.norm(o.optimized_params)),
            "max_residual": getattr(o, "max_residual", float("nan")),
            "kkt_stationarity": getattr(o, "kkt_stationarity", float("nan")),
            "kkt_passed": int(bool(getattr(o, "kkt_passed", False))),
            "accepted": int(bool(getattr(o, "accepted", False))),
        })

    fieldnames = list(rows[0].keys())

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_cumulative_residuals(gene, gene_data, real_timepoints, out_dir=None):
    """Plot the cumulative sum of residuals over time for each site of a gene.

    Saves ``OUT_DIR/<gene>_cumulative_residuals_.png``.

    Args:
        gene (str): Gene name.
        gene_data (dict): Entry of ``build_genes_data`` with ``"psites"`` and ``"residuals"``.
        real_timepoints (array-like): Time points in minutes.
        out_dir (str | Path | None): Folder for the output files; defaults to ``OUT_DIR`` from config.toml.
    """
    out_dir = constants.OUT_DIR if out_dir is None else out_dir
    cmap = plt.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(len(gene_data["psites"]))]
    plt.figure(figsize=(8, 8))
    for i, psite in enumerate(gene_data["psites"]):
        plt.plot(real_timepoints, np.cumsum(gene_data["residuals"][i]),
                 label=f"{psite}", marker='o', color=colors[i],
                 alpha=0.8, markeredgecolor='black')
    plt.title(f"{gene}")
    plt.xlabel("Time (minutes)")
    plt.ylabel("Cumulative Residuals")
    plt.grid(True, alpha=0.2)
    plt.legend(title="Residue_Position")
    plt.tight_layout()
    filename = f"{out_dir}/{gene}_cumulative_residuals_.png"
    plt.savefig(filename, format='png', dpi=300)
    plt.close()


def plot_autocorrelation_residuals(gene, gene_data, real_timepoints, out_dir=None):
    """Plot the residual autocorrelation of each site of a gene on one axis.

    Uses ``len(real_timepoints) - 1`` lags and a 97% confidence band (``alpha=0.03``). Saves
    ``OUT_DIR/<gene>_autocorrelation_residuals_.png``.

    Args:
        gene (str): Gene name.
        gene_data (dict): Entry of ``build_genes_data`` with ``"psites"`` and ``"residuals"``.
        real_timepoints (array-like): Time points; only their number is used.
        out_dir (str | Path | None): Folder for the output files; defaults to ``OUT_DIR`` from config.toml.
    """
    out_dir = constants.OUT_DIR if out_dir is None else out_dir
    plt.figure(figsize=(8, 8))
    for i, psite in enumerate(gene_data["psites"]):
        plot_acf(gene_data["residuals"][i], lags=len(real_timepoints) - 1,
                 alpha=0.03, ax=plt.gca(), label=f"{psite}", )
    plt.title(f"{gene}")
    plt.xlabel("Lags")
    plt.ylabel("Autocorrelation")
    plt.tight_layout()
    filename = f"{out_dir}/{gene}_autocorrelation_residuals_.png"
    plt.savefig(filename, format='png', dpi=300)
    plt.close()


def plot_histogram_residuals(gene, gene_data, real_timepoints, out_dir=None):
    """Plot a residual histogram (20 bins, with KDE) for each site of a gene on one axis.

    Saves ``OUT_DIR/<gene>_histogram_residuals_.png``.

    Args:
        gene (str): Gene name.
        gene_data (dict): Entry of ``build_genes_data`` with ``"psites"`` and ``"residuals"``.
        real_timepoints (array-like): Not used.
        out_dir (str | Path | None): Folder for the output files; defaults to ``OUT_DIR`` from config.toml.
    """
    out_dir = constants.OUT_DIR if out_dir is None else out_dir
    cmap = plt.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(len(gene_data["psites"]))]
    plt.figure(figsize=(8, 8))
    for i, psite in enumerate(gene_data["psites"]):
        sns.histplot(gene_data["residuals"][i], bins=20, kde=True,
                     color=colors[i], label=f"{psite}", alpha=0.8)
    plt.title(f"{gene}")
    plt.xlabel("Residuals")
    plt.ylabel("Frequency")
    plt.grid(True, alpha=0.2)
    plt.legend(title="Residue_Position")
    plt.tight_layout()
    filename = f"{out_dir}/{gene}_histogram_residuals_.png"
    plt.savefig(filename, format='png', dpi=300)
    plt.close()


def plot_qqplot_residuals(gene, gene_data, real_timepoints, out_dir=None):
    """Plot normal Q-Q plots of the residuals of each site of a gene on one axis.

    Saves ``OUT_DIR/<gene>_qqplot_residuals_.png`` and closes all figures.

    Args:
        gene (str): Gene name.
        gene_data (dict): Entry of ``build_genes_data`` with ``"psites"`` and ``"residuals"``.
        real_timepoints (array-like): Not used.
        out_dir (str | Path | None): Folder for the output files; defaults to ``OUT_DIR`` from config.toml.
    """
    out_dir = constants.OUT_DIR if out_dir is None else out_dir
    plt.figure(figsize=(8, 8))
    for i, psite in enumerate(gene_data["psites"]):
        qqplot(gene_data["residuals"][i], line='s', ax=plt.gca())
    plt.title(f"{gene}")
    plt.tight_layout()
    filename = f"{out_dir}/{gene}_qqplot_residuals_.png"
    plt.savefig(filename, format='png', dpi=300)
    plt.close('all')


def plot_multistart_summary_runtime_overlay(
        summary_csv,
        out_path=None,
        figsize=(8, 8),
        x_col="rank",
        y_col="fun",
        c_col="runtime_s",
        success_col="success",
        cv_col="constr_violation",
        annotate_best=True,
):
    """Plot final objective against run rank from a multistart summary CSV, colored by runtime.

    If the success or constraint-violation columns exist, points that are unsuccessful or have a
    violation above 1e-8 are drawn faded. The figure is not closed.

    Args:
        summary_csv (str | Path): Path to the CSV written by ``export_outcomes_to_csv``.
        out_path (str | Path | None): If given, the figure is saved there at 300 dpi.
        figsize (tuple): Figure size in inches.
        x_col (str): Column for the x axis (rank).
        y_col (str): Column for the y axis (objective value).
        c_col (str): Column for the point color (runtime in seconds).
        success_col (str): Success column (0/1), used if present.
        cv_col (str): Constraint-violation column, used if present.
        annotate_best (bool): Label the best run (rank 1, else the lowest objective) with its value.

    Returns:
        tuple: ``(fig, ax, df)``: the Matplotlib figure and axis and the sorted DataFrame.
    """
    summary_csv = Path(summary_csv)
    df = pd.read_csv(summary_csv)

    df = df.sort_values(by=x_col, ascending=True).reset_index(drop=True)

    x = df[x_col].to_numpy(dtype=float)
    y = df[y_col].to_numpy(dtype=float)
    c = df[c_col].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=figsize)

    # Fade unsuccessful or infeasible points when those columns exist
    has_success = success_col in df.columns
    has_cv = cv_col in df.columns

    if has_success or has_cv:
        ok = np.ones(len(df), dtype=bool)
        if has_success:
            ok &= df[success_col].astype(int).to_numpy() == 1
        if has_cv:
            ok &= df[cv_col].to_numpy(dtype=float) <= 1e-8

        sc_ok = ax.scatter(x[ok], y[ok], c=c[ok], s=28, linewidths=0)
        if (~ok).any():
            ax.scatter(x[~ok], y[~ok], c=c[~ok], s=28, linewidths=0, alpha=0.25)
    else:
        sc_ok = ax.scatter(x, y, c=c, s=28, linewidths=0)

    # Colorbar (runtime overlay)
    cbar = fig.colorbar(sc_ok, ax=ax)
    cbar.set_label("Runtime (s)")

    ax.set_xlabel("Run rank")
    ax.set_ylabel("Final objective")

    # About 8 x ticks for 16 or more runs
    n = len(df)
    if n >= 16:
        step = max(1, n // 8)
        ax.set_xticks(np.arange(1, n + 1, step))
    ax.set_xlim(0.5, n + 0.5)

    # y-limits with small padding
    y_min, y_max = float(np.min(y)), float(np.max(y))
    pad = 0.03 * (y_max - y_min) if y_max > y_min else 0.01
    ax.set_ylim(y_min - pad, y_max + pad)

    ax.grid(True, alpha=0.25)

    if annotate_best:
        # Prefer rank==1; fallback to min fun
        if (df[x_col] == 1).any():
            i_best = int(df.index[df[x_col] == 1][0])
        else:
            i_best = int(np.argmin(y))

        ax.annotate(
            f"best: {y[i_best]:.6g}",
            xy=(x[i_best], y[i_best]),
            xytext=(6, 6),
            textcoords="offset points",
        )

    fig.tight_layout()

    if out_path is not None:
        out_path = Path(out_path)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")

    return fig, ax, df
