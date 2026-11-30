"""Constraint checks and summary statistics on the KinOpt results workbook.

Reads the results workbook written by `kinopt.local` (`OUT_FILE`), checks that α sums to 1 per
(gene, phosphosite) and β sums to 1 per kinase, summarizes residuals and observed values, logs the summaries
(also as LaTeX tables), and saves a constraint-violation plot and a per-protein plot of observed-value
statistics to `OUT_DIR`. Despite the module name, no KKT conditions (stationarity, complementary slackness,
multipliers) are computed. The entry point is `post_optimization_results`, called at the end of `kinopt.local`.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from kinopt.local.config.constants import OUT_FILE, OUT_DIR
from kinopt.local.config.logconf import setup_logger

logger = setup_logger()


def generate_latex_table(summary_dict, table_caption, table=None):
    """Format a summary dictionary as a two-column LaTeX table (Metric, Value).

    Args:
        summary_dict (dict): Metric names mapped to values; one table row per entry.
        table_caption (str): Caption for the table.
        table (str): Unused.

    Returns:
        str: LaTeX source of a `table` environment with a `tabular` and the caption.
    """
    latex_table = "\n\\begin{table}[H]\n\\centering\n\\begin{tabular}{|l|c|}\\hline\n"
    latex_table += "Metric & Value \\\\ \\hline\n"
    for key, value in summary_dict.items():
        latex_table += f"{key} & {value} \\\\ \\hline\n"
    latex_table += "\\end{tabular}\n"
    latex_table += f"\\caption{{{table_caption}}}\n\\end{table}\n"
    return latex_table


def print_primal_feasibility_results(primal_summary, alpha_violations, beta_violations, logger_obj=None):
    """Log the primal feasibility summary and the α and β constraint violations at INFO level.

    Args:
        primal_summary (dict | Series): Summary entries; each key and value is logged on one line.
        alpha_violations (dict | Series): α sums that differ from 1, keyed by (gene, phosphosite).
        beta_violations (dict | Series): β sums that differ from 1, keyed by kinase.
        logger_obj (logging.Logger): Logger to write to. Defaults to the module logger.
    """
    if logger_obj is None:
        logger_obj = logger
    logger_obj.info("Primal Feasibility Summary:")
    for key, value in primal_summary.items():
        logger_obj.info(f"{key}: {value}")

    logger_obj.info("Alpha Violations:")
    for index, value in alpha_violations.items():
        logger_obj.info(f"{index}: {value}")

    logger_obj.info("Beta Violations:")
    for index, value in beta_violations.items():
        logger_obj.info(f"{index}: {value}")


def print_sensitivity_and_active_constraints(sensitivity_summary, active_constraints_summary, logger_obj=None):
    """Log the sensitivity summary and the active-constraints summary at INFO level.

    Args:
        sensitivity_summary (dict): Summary entries; each key and value is logged on one line.
        active_constraints_summary (dict): Summary entries; each key and value is logged on one line.
        logger_obj (logging.Logger): Logger to write to. Defaults to the module logger.
    """
    if logger_obj is None:
        logger_obj = logger
    logger_obj.info("Sensitivity Summary:")
    for key, value in sensitivity_summary.items():
        logger_obj.info(f"{key}: {value}")
    logger_obj.info("Active Constraints Summary:")
    for key, value in active_constraints_summary.items():
        logger_obj.info(f"{key}: {value}")


def plot_constraint_violations(alpha_violations, beta_violations, out_dir):
    """Plot α and β constraint violations per protein as a stacked bar chart.

    Absolute α violations are summed per gene; β violations are matched to the same gene names (0 where
    a gene has no β entry). Bars are sorted by total violation. Saves `constraint_violations.png` in `out_dir`.

    Args:
        alpha_violations (Series): α sums that differ from 1, indexed by ('Gene', 'Psite').
        beta_violations (Series): β sums that differ from 1, indexed by kinase.
        out_dir (str | Path): Directory to save the plot in.
    """
    # Kinases without a matching gene in the alpha index are dropped by the reindex.
    alpha_violations_abs = alpha_violations.abs().groupby('Gene').sum()
    beta_violations_abs = beta_violations.abs().reindex(alpha_violations_abs.index, fill_value=0)
    combined = pd.DataFrame({
        "Alpha Violations": alpha_violations_abs,
        "Beta Violations": beta_violations_abs
    })
    combined['Total Violations'] = combined.sum(axis=1)
    combined = combined.sort_values(by="Total Violations", ascending=True)
    top_proteins = combined.tail(5).index

    plt.figure(figsize=(8, 8))
    bar_alpha = plt.bar(combined.index, combined["Alpha Violations"], color='dodgerblue', label=r'$\alpha$')
    bar_beta = plt.bar(combined.index, combined["Beta Violations"], bottom=combined["Alpha Violations"],
                       color='lightgreen', label=r'$\beta$')

    # Intended to colour the 5 largest totals red, but bar.get_x() is a float position, not a protein name,
    # so no bar matches and none is recoloured.
    for bar in bar_alpha:
        if bar.get_x() in top_proteins:
            bar.set_color('red')
    for bar in bar_beta:
        if bar.get_x() in top_proteins:
            bar.set_color('red')

    plt.xlabel("Proteins")
    plt.ylabel("Constraint Violations")
    plt.xticks(rotation=45, ha='right')
    plt.legend()
    plt.tight_layout()
    plt.savefig(str(Path(out_dir) / "constraint_violations.png"), dpi=300)
    plt.close()


def plot_sensitivity_analysis(sensitivity_analysis, out_dir):
    """Plot per-protein min, mean and max "sensitivity" as stacked horizontal bars.

    The values are averaged over the phosphosites of each gene ('GeneID'). The three bars are stacked end to
    end, so each segment's length, not its end position, is the value. Saves `sensitivity.png` in `out_dir`.

    Args:
        sensitivity_analysis (DataFrame): Table with columns 'GeneID', 'Sensitivity Mean', 'Max Sensitivity'
            and 'Min Sensitivity', as built by `process_excel_results`.
        out_dir (str | Path): Directory to save the plot in.
    """
    summary = sensitivity_analysis.groupby("GeneID")[["Sensitivity Mean", "Max Sensitivity", "Min Sensitivity"]].mean()
    summary = summary.sort_values(by="Sensitivity Mean", ascending=True)

    plt.figure(figsize=(8, 8))
    bar_min = plt.barh(summary.index, summary["Min Sensitivity"], color='lightgreen', label='Min')
    bar_mean = plt.barh(summary.index, summary["Sensitivity Mean"],
                        left=summary["Min Sensitivity"], color='dodgerblue', label='Mean')
    bar_max = plt.barh(summary.index, summary["Max Sensitivity"],
                       left=summary["Min Sensitivity"] + summary["Sensitivity Mean"],
                       color='coral', label='Max')
    plt.xlabel("Sensitivity")
    plt.ylabel("Proteins")
    plt.legend()
    plt.tight_layout()
    plt.savefig(str(Path(out_dir) / "sensitivity.png"), dpi=300)
    plt.close()


def process_excel_results(file_path=OUT_FILE):
    """Read the results workbook, check the α and β constraints and summarize residuals.

    Reads the sheets 'Alpha Values', 'Beta Values', 'Estimated' and 'Observed'. Then:

    - sums α per ('Gene', 'Psite') and β per 'Kinase' and keeps the sums that are not exactly 1;
    - computes residuals (observed minus estimated, time-point columns from the third column on) and their
      gradient along time, and logs min/max/mean of both as a LaTeX table;
    - logs min/max/mean of the observed values as a LaTeX "Sensitivity Summary" table. These "sensitivity"
      values are statistics of the observed data, not derivatives of the fit;
    - builds a per-site table of observed mean/max/min and lists sites with any observed value >= 0.75.

    Args:
        file_path (str | Path): Path to the results workbook. Defaults to `OUT_FILE`.

    Returns:
        dict: Results with keys:

            - 'alpha_values', 'beta_values', 'estimated_values', 'observed_values' (DataFrame): the sheets read.
            - 'alpha_constraint_violations' (Series): α sums != 1, indexed by ('Gene', 'Psite').
            - 'beta_constraint_violations' (Series): β sums != 1, indexed by 'Kinase'.
            - 'residuals_summary' (dict): max/min/mean of residuals and of their time gradient.
            - 'sensitivity_summary' (dict): max/min/mean of the observed values.
            - 'sensitivity_analysis' (DataFrame): per-site 'GeneID', 'Psite', 'Sensitivity Mean',
              'Max Sensitivity', 'Min Sensitivity' of the observed values.
            - 'high_sensitivity_sites' (list[tuple]): (gene, phosphosite) pairs with an observed value >= 0.75;
              a site appears once per time point that passes the threshold.
    """
    alpha_values = pd.read_excel(file_path, sheet_name='Alpha Values')
    beta_values = pd.read_excel(file_path, sheet_name='Beta Values')
    estimated_values = pd.read_excel(file_path, sheet_name='Estimated')
    observed_values = pd.read_excel(file_path, sheet_name='Observed')

    # Exact float comparison: sums that differ from 1 only by rounding error count as violations.
    alpha_sum = alpha_values.groupby(['Gene', 'Psite'])['Alpha'].sum()
    alpha_violations = alpha_sum[alpha_sum != 1]
    beta_sum = beta_values.groupby(['Kinase'])['Beta'].sum()
    beta_violations = beta_sum[beta_sum != 1]

    # The first two columns are gene and phosphosite; the rest are time points.
    observed_matrix = observed_values.iloc[:, 2:].values
    estimated_matrix = estimated_values.iloc[:, 2:].values
    residuals = observed_matrix - estimated_matrix
    gradients = np.gradient(residuals, axis=1)
    residuals_summary = {
        "Max Residual": round(np.max(residuals), 2),
        "Min Residual": round(np.min(residuals), 2),
        "Mean Residual": round(np.mean(residuals), 2),
        "Max Gradient": round(np.max(gradients), 2),
        "Min Gradient": round(np.min(gradients), 2),
        "Mean Gradient": round(np.mean(gradients), 2)
    }
    sensitivity_summary = {
        "Max Sensitivity": round(np.max(observed_matrix), 2),
        "Min Sensitivity": round(np.min(observed_matrix), 2),
        "Mean Sensitivity": round(np.mean(observed_matrix), 2)
    }

    latex_res_table = generate_latex_table(residuals_summary, "Residual Summary")
    latex_sens_table = generate_latex_table(sensitivity_summary, "Sensitivity Summary")
    logger.info(latex_res_table)
    logger.info(latex_sens_table)

    sensitivity_analysis = pd.DataFrame({
        "GeneID": observed_values.iloc[:, 0],
        "Psite": observed_values.iloc[:, 1],
        "Sensitivity Mean": observed_matrix.mean(axis=1),
        "Max Sensitivity": np.max(observed_matrix, axis=1),
        "Min Sensitivity": np.min(observed_matrix, axis=1)
    })

    high_thresh = 0.75
    high_sites_idx = np.where(observed_matrix >= high_thresh)[0]
    high_sites = [
        (observed_values.iloc[i, 0], observed_values.iloc[i, 1])
        for i in high_sites_idx
    ]

    results = {
        "alpha_values": alpha_values,
        "beta_values": beta_values,
        "estimated_values": estimated_values,
        "observed_values": observed_values,
        "alpha_constraint_violations": alpha_violations,
        "beta_constraint_violations": beta_violations,
        "residuals_summary": residuals_summary,
        "sensitivity_summary": sensitivity_summary,
        "sensitivity_analysis": sensitivity_analysis,
        "high_sensitivity_sites": high_sites,
    }
    return results


def post_optimization_results():
    """Run the constraint checks on `OUT_FILE`, save the plots to `OUT_DIR` and log the summaries.

    Calls `process_excel_results`, saves `constraint_violations.png` and `sensitivity.png` in `OUT_DIR`, and
    logs the violations and summaries.

    Returns:
        dict: The dictionary returned by `process_excel_results`.
    """
    results = process_excel_results()
    plot_constraint_violations(results["alpha_constraint_violations"], results["beta_constraint_violations"], OUT_DIR)
    plot_sensitivity_analysis(results["sensitivity_analysis"], OUT_DIR)

    # The α violations are passed as the primal summary and the sensitivity summary is passed twice;
    # no separate primal-feasibility or active-constraints summary is computed.
    print_primal_feasibility_results(results["alpha_constraint_violations"],
                                     results["alpha_constraint_violations"],
                                     results["beta_constraint_violations"])
    print_sensitivity_and_active_constraints(results["sensitivity_summary"],
                                             results["sensitivity_summary"])
    return results
