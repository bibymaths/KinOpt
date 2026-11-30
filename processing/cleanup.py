"""Build the KinOpt input CSV files from raw data files.

Raw files are read from `processing/raw/` (not tracked in git): `CollecTRI.csv`, `input2.csv`
(kinase-phosphosite interactions), `MS_Gaussian_updated_09032023.csv` (phosphoproteomics time series) and
`Rout_LimmaTable.csv` (mRNA time series). Outputs are written to `processing/`:

- `input1.csv`: phosphosite time series (fold change), columns `GeneID, Psite, x1..x14`.
- `input1_wstd.csv`: the same with standard deviations `x1_std..x14_std`.
- `input2.csv`: copy of the raw kinase-phosphosite interaction file.
- `input3.csv`: mRNA time series (fold change), columns `GeneID, x1..x9`.
- `input4.csv`: TF-mRNA interactions, columns `Source, Target`.

Run as a script (`python -m processing.cleanup`) to build all files, replace gene IDs with symbols via
MyGene.info (network access needed), and copy the results to `kinopt/data/` and `tfopt/data/`.

All outputs are written to `processing/` (absolute paths); importing the module has no side effects.
"""
import os 
import shutil
import pandas as pd
import numpy as np
import mygene, os, concurrent.futures
from tqdm import tqdm
from pathlib import Path
from config.logconf import LazyLogger

logger = LazyLogger(name=__name__)
 

ROOT = Path(__file__).resolve().parent.parent  # repository root
BASE = Path(__file__).parent  # …/processing

# Raw input files (not tracked in git).
base_dir = BASE / "raw"


def process_collecttri():
    """Build the TF-mRNA interaction table `input4.csv` from CollecTRI.

    Reads `raw/CollecTRI.csv`, drops TF complexes (sources starting with `COMPLEX`), keeps the gene symbol
    columns as `Source` (TF) and `Target` (mRNA), removes empty and duplicate rows, and keeps only targets that
    appear in the `GeneID` column of `raw/input2.csv`. Writes `input4.csv` and copies `raw/input2.csv` to
    `input2.csv` in `processing/`.
    """

    df = pd.read_csv(os.path.join(base_dir, "CollecTRI.csv"))

    # The model has no TF complexes, only single TFs.
    df = df[~df['source'].str.startswith('COMPLEX')]

    df_readable = df[['source_genesymbol', 'target_genesymbol']].rename(
        columns={'source_genesymbol': 'Source', 'target_genesymbol': 'Target'}
    )
    df_readable = df_readable.dropna()
    df_readable = df_readable[df_readable['Source'].str.strip() != '']
    df_readable = df_readable[df_readable['Target'].str.strip() != '']
    df_readable = df_readable.drop_duplicates()

    # Genes of the kinase-phosphosite interaction file.
    df_genes = pd.read_csv(os.path.join(base_dir, "input2.csv"))
    df_genes = df_genes[['GeneID']].rename(columns={'GeneID': 'Target'})
    df_genes = df_genes.dropna()
    df_genes = df_genes[df_genes['Target'].str.strip() != '']
    df_genes = df_genes.drop_duplicates()

    # Keep only interactions where Target (mRNAs) is present in input2.csv
    df_readable = df_readable[df_readable['Target'].isin(df_genes['Target'])]

    df_readable.to_csv(BASE / "input4.csv", index=False)

    shutil.copy(os.path.join(base_dir, "input2.csv"), BASE / "input2.csv")

    logger.info("Saved TF-mRNA interactions to input4.csv")


def format_site(site):
    """Upper-case the residue part of a phosphosite label.

    For labels with an underscore (for example `s_15`), only the part before the first underscore is
    upper-cased (`S_15`); other labels are upper-cased completely.

    Args:
        site (str): Phosphosite label, or NaN.

    Returns:
        str: The formatted label, or an empty string for NaN or empty input.
    """
    if pd.isna(site) or site == '':
        return ''
    if '_' in site:
        before, after = site.split('_', 1)
        return before.upper() + '_' + after
    else:
        return site.upper()


def process_msgauss():
    """Build the phosphosite time series `input1.csv` from the MS Gaussian table.

    Reads `raw/MS_Gaussian_updated_09032023.csv`, converts `predict_mean` (log2 fold change) to fold change
    `2**predict_mean`, and pivots to one row per `(GeneID, Psite)` with time points `unit_time` 0-13 as
    columns `x1..x14`. Keeps rows whose site starts with `Y_`, `S_` or `T_`, or has no site (protein level),
    and writes them to `input1.csv`.
    """

    df = pd.read_csv(os.path.join(base_dir, "MS_Gaussian_updated_09032023.csv"))

    df['Psite'] = df['site'].fillna('').astype(str)

    # Fold change from log2 fold change.
    df['predict_trans'] = 2 ** df['predict_mean']

    # To keep log2 fold change instead:
    # df['predict_trans'] = df['predict_mean']

    # Pivot so that each (GeneID, Psite) pair has time series values per unit_time (0-13)
    pivot_df = df.pivot_table(
        index=['GeneID', 'Psite'],
        columns='unit_time',
        values='predict_trans',
        aggfunc='first'
    ).reset_index()

    # Rename time point columns to x1 to x14 and format the Psite column
    new_names = {i: f'x{i + 1}' for i in range(14)}
    pivot_df.rename(columns=new_names, inplace=True)
    pivot_df['Psite'] = pivot_df['Psite'].apply(format_site)

    # Unfiltered table; overwritten by the filtered one below.
    pivot_df.to_csv(BASE / "input1.csv", index=False)

    # Filter to keep only rows where 'Psite' starts with Y_, S_, T_, or is empty
    kinopt_df = pivot_df[
        pivot_df['Psite'].str.startswith(('Y_', 'S_', 'T_')) | (pivot_df['Psite'] == '')]

    # Save the filtered time series to input1.csv
    kinopt_df.to_csv(BASE / "input1.csv", index=False)

    logger.info("Saved MS Gaussian (predict_mean) time series to input1.csv")


def process_msgauss_std():
    """Build `input1_wstd.csv`: phosphosite fold changes with their standard deviations.

    Reads `raw/MS_Gaussian_updated_09032023.csv`, converts `predict_mean` to fold change `2**predict_mean`
    and propagates `predict_std` to the fold-change scale. Writes one row per `(GeneID, Psite)` with columns
    `x1..x14` and `x1_std..x14_std`, keeping the same sites as `process_msgauss`.
    """
    df = pd.read_csv(os.path.join(base_dir, "MS_Gaussian_updated_09032023.csv"))
    df['Psite'] = df['site'].fillna('').astype(str)

    # Fold change from log2 fold change.
    df['predict_trans'] = 2 ** df['predict_mean']

    # To keep log2 fold change instead:
    # df['predict_trans'] = df['predict_mean']

    # Error propagation: sigma_y = 2^(x) * ln(2) * sigma_x
    df['predict_trans_std'] = df['predict_trans'] * np.log(2) * df['predict_std']

    # Pivot for the transformed means
    pivot_trans = df.pivot_table(
        index=['GeneID', 'Psite'],
        columns='unit_time',
        values='predict_trans',
        aggfunc='first'
    ).reset_index()

    pivot_trans = pivot_trans.rename(columns={i: f'x{i + 1}' for i in range(14)})

    # Pivot for the transformed standard deviations
    pivot_std = df.pivot_table(
        index=['GeneID', 'Psite'],
        columns='unit_time',
        values='predict_trans_std',
        aggfunc='first'
    ).reset_index()
    pivot_std = pivot_std.rename(columns={i: f'x{i + 1}_std' for i in range(14)})

    # Merge the two pivot tables and format Psite
    result = pd.merge(pivot_trans, pivot_std, on=['GeneID', 'Psite'])
    result['Psite'] = result['Psite'].apply(format_site)

    # Filter to keep only rows where 'Psite' starts with Y_, S_, T_, or is empty
    result = result[result['Psite'].str.startswith(('Y_', 'S_', 'T_')) | (result['Psite'] == '')]

    result.to_csv(BASE / "input1_wstd.csv", index=False)

    logger.info("Saved MS Gaussian time-series with standard deviations to input1_wstd.csv")


def process_routlimma():
    """Build the mRNA time series `input3.csv` from the Rout limma table.

    Reads `raw/Rout_LimmaTable.csv`, keeps `GeneID` and the nine contrasts from 4 min to 16 h against control,
    renames them `x1..x9`, converts the log2 fold changes to fold changes `2**value`, and writes `input3.csv`.
    """

    df = pd.read_csv(os.path.join(base_dir, "Rout_LimmaTable.csv"))
    selected_cols = [
        'GeneID',
        'Min4vsCtrl', 'Min8vsCtrl', 'Min15vsCtrl', 'Min30vsCtrl',
        'Hr1vsCtrl', 'Hr2vsCtrl', 'Hr4vsCtrl', 'Hr8vsCtrl', 'Hr16vsCtrl'
    ]
    df_new = df[selected_cols]

    # Rename the condition columns to x1 to x9
    rename_mapping = {
        'Min4vsCtrl': 'x1',
        'Min8vsCtrl': 'x2',
        'Min15vsCtrl': 'x3',
        'Min30vsCtrl': 'x4',
        'Hr1vsCtrl': 'x5',
        'Hr2vsCtrl': 'x6',
        'Hr4vsCtrl': 'x7',
        'Hr8vsCtrl': 'x8',
        'Hr16vsCtrl': 'x9'
    }
    df_new = df_new.rename(columns=rename_mapping)

    # Fold change from log2 fold change.
    for col in rename_mapping.values():

        df_new[col] = 2 ** df_new[col]

        # To keep log2 fold change instead:
        # df_new[col] = df_new[col]

    df_new.to_csv(BASE / "input3.csv", index=False)

    logger.info("Saved Rout Limma time series - mRNA to input3.csv")


def update_gene_symbols(filename):
    """Replace the gene IDs in a CSV file's `GeneID` column with gene symbols, in place.

    Queries MyGene.info for human genes (scopes Ensembl gene, Entrez gene and symbol; network access needed).
    IDs without a hit are kept unchanged. The file is overwritten.

    Args:
        filename (str | Path): Path to a CSV file with a `GeneID` column.
    """
    df = pd.read_csv(filename)
    df['GeneID'] = df['GeneID']
    unique_gene_ids = list(df["GeneID"].unique())

    # One bulk query for all unique IDs.
    mg = mygene.MyGeneInfo()
    query_results = mg.querymany(unique_gene_ids,
                                 scopes='ensembl.gene,entrezgene,symbol',
                                 species='human',
                                 as_dataframe=True)

    # The 'notfound' column only exists when some IDs had no hit.
    if 'notfound' in query_results.columns:
        query_results = query_results[query_results['notfound'] != True]

    # Query results are indexed by the queried ID as a string.
    mapping = query_results['symbol'].to_dict()

    def map_geneid(geneid):
        """Map one gene ID to its symbol.

        Args:
            geneid: Gene ID to look up.

        Returns:
            The gene symbol, or `geneid` unchanged if there was no hit.
        """
        return mapping.get(str(geneid), geneid)

    with concurrent.futures.ThreadPoolExecutor() as executor:
        results = list(tqdm(executor.map(map_geneid, df["GeneID"]), total=len(df["GeneID"]),
                            desc=f"Processing {filename}"))

    df["GeneID"] = results
    df.to_csv(filename, index=False)
    logger.info(f"Updated gene symbols in {filename}")


def move_processed_files():
    """Copy the processed input files to the optimizer data folders, then delete them from `processing/`.

    Copies `input1.csv` and `input2.csv` to `kinopt/data/`, and `input1.csv`, `input3.csv` and `input4.csv` to
    `tfopt/data/` (created if missing; `tfopt` is a PhosKinTime module that is not part of this repository).
    Missing files are logged and skipped. Files copied at least once are then removed from `processing/`;
    `input1_wstd.csv` is not moved.
    """

    tf_data_dir = ROOT / "tfopt" / "data"
    kin_data_dir = ROOT / "kinopt" / "data"

    os.makedirs(tf_data_dir, exist_ok=True)
    os.makedirs(kin_data_dir, exist_ok=True)

    kinopt_files = [
        "input1.csv",
        "input2.csv"
    ]
    tfopt_files = [
        "input1.csv",
        "input3.csv",
        "input4.csv"
    ]

    copied_files = set()

    for f in kinopt_files:
        src = BASE / f
        dst = kin_data_dir / f
        if src.exists():
            shutil.copy(src, dst)
            copied_files.add(f)
            logger.info(f"Copied {f} to {kin_data_dir}")
        else:
            logger.info(f"{f} not found for kinopt.")

    for f in tfopt_files:
        src = BASE / f
        dst = tf_data_dir / f
        if src.exists():
            shutil.copy(src, dst)
            copied_files.add(f)
            logger.info(f"Copied {f} to {tf_data_dir}")
        else:
            logger.info(f"{f} not found for tfopt.")

    # Remove only the files that were successfully copied
    for f in copied_files:
        src = BASE / f
        if src.exists():
            os.remove(src)
            logger.info(f"Removed {f} from {BASE}")


if __name__ == "__main__":

    # 1. Process CollecTRI - TF interactions with mRNA
    process_collecttri()

    # 2. Process MS Gaussian - Time series data with proteins and its phosphorylation sites
    process_msgauss()

    # 3. Process MS Gaussian to keep standard deviation data for each time point
    # Possible Usage: Plotting error bars, error propagation, etc.
    process_msgauss_std()

    # 4. Process Rout Limma - Time series data mRNA
    process_routlimma()

    # Files whose GeneID column holds IDs; input2.csv and input4.csv already use symbols.
    replace_ID_to_Symbol = [
        "input1.csv",
        "input1_wstd.csv",
        "input3.csv"
    ]

    # 5. Update gene symbols in the specified files
    for file in replace_ID_to_Symbol:
        update_gene_symbols(BASE / file)

    # 6. Move processed files to kinopt/data/ and tfopt/data/
    move_processed_files()

    # 7. Log file:// links to the output files
    kinopt_outputs = [
        ROOT / "kinopt" / "data" / "input1.csv",
        ROOT / "kinopt" / "data" / "input2.csv"
    ]

    tfopt_outputs = [
        ROOT / "tfopt" / "data" / "input1.csv",
        ROOT / "tfopt" / "data" / "input3.csv",
        ROOT / "tfopt" / "data" / "input4.csv"
    ]

    logger.info("\n[KinOpt Output Files]")
    for fpath in kinopt_outputs:
        if fpath.exists():
            logger.info(f"  {fpath.as_uri()}")

    logger.info("[TFOpt Output Files]")
    for fpath in tfopt_outputs:
        if fpath.exists():
            logger.info(f"  {fpath.as_uri()}")

""" 
These IDs, cannot be converted to Symbols in MS Gaussian:

4 input query terms found no hit:	['55747', '283331', '729269', '100133171']   
 
Latest:

6 input query terms found no hit:       ['55747', '283331', '377711', '649055', '729269', '100133171']
"""
