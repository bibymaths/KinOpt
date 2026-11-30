"""Post-fit analysis pipeline for the KinOpt results workbook.

`optimization_performance` is called at the end of `kinopt.local`. This module has no
`if __name__ == "__main__"` block, so `python -m kinopt.fitanalysis` (Pixi task `kinopt-fitanalysis`)
only imports it and runs no analysis.
"""
import pandas as pd
from sklearn.preprocessing import StandardScaler

from kinopt.fitanalysis.helpers.postfit import goodnessoffit, reshape_alpha_beta, perform_pca, plot_pca, perform_tsne, \
    additional_plots, create_sankey_from_network, important_connections
from kinopt.local.config.constants import OUT_FILE, OUT_DIR


def optimization_performance():
    """Run the post-fit analysis on the results workbook and write plots and tables.

    Reads the sheets 'Alpha Values', 'Beta Values', 'Estimated', 'Observed' and 'Residuals' from `OUT_FILE`,
    then writes to `OUT_DIR`:

    - goodness-of-fit and KL-divergence plots (`goodnessoffit`);
    - per-gene PCA and t-SNE plots of the standardized α and β values (`plot_pca`);
    - parameter distribution and residual plots (`additional_plots`);
    - `kinase_substrate.csv` with columns KinaseID, TargetID, KinaseActivity (the α value) and
      PhosphoSiteID (the phosphosite with underscores removed);
    - `sankey.html`, a Sankey diagram of kinase to substrate α weights (`create_sankey_from_network`);
    - `top_connections.csv`, the 20 largest α connections (`important_connections`).
    """

    file_path = OUT_FILE
    output_dir = OUT_DIR
    alpha_values = pd.read_excel(file_path, sheet_name='Alpha Values')
    beta_values = pd.read_excel(file_path, sheet_name='Beta Values')
    estimated_df = pd.read_excel(file_path, sheet_name='Estimated')
    observed_df = pd.read_excel(file_path, sheet_name='Observed')
    residuals_df = pd.read_excel(file_path, sheet_name='Residuals')
    goodnessoffit(estimated_df, observed_df)
    df = reshape_alpha_beta(alpha_values, beta_values)
    result_df_sorted = perform_pca(df)
    plot_pca(result_df_sorted, 'PCA')
    numeric_df = df[['Value']].copy()
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(numeric_df)
    tsne_result_df_sorted = perform_tsne(scaled_data, df)
    plot_pca(tsne_result_df_sorted, 'tSNE')
    additional_plots(df, scaled_data, alpha_values, beta_values, residuals_df)
    combined_alpha = alpha_values.rename(columns={'Gene': 'Target', 'Kinase': 'Source', 'Alpha': 'Value'})
    combined_alpha['Type'] = 'Alpha'
    data = combined_alpha.dropna(subset=['Source', 'Target'])
    ks = data.rename(columns={
        'Source': 'KinaseID',
        'Target': 'TargetID',
        'Value': 'KinaseActivity',
        'Psite': 'PhosphoSiteID'
    })
    # Removing underscores in the 'PhosphoSiteID' column
    ks['PhosphoSiteID'] = ks['PhosphoSiteID'].str.replace('_', '', regex=False)
    ks = ks[['KinaseID', 'TargetID', 'KinaseActivity', 'PhosphoSiteID']]
    ks.to_csv(f'{OUT_DIR}/kinase_substrate.csv')
    create_sankey_from_network(output_dir, data, "Phosphorylation Connections")
    important_connections(output_dir, data)
