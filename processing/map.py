"""Map KinOpt and TFopt results onto kinase, TF and mRNA tables for network tools such as Cytoscape.

Run as a script (`python -m processing.map`) to read `data/kinopt_results.xlsx` and `data/tfopt_results.xlsx`
(sheet `Alpha Values`) and write to `mapping/`:

- `mapping.csv`: one row per (mRNA, phosphosite) with its kinases, TFs and their weights.
- `mapping_.csv`: Cytoscape edge table (`Source, Target, Interaction, Strength, Psite`).
- `nodes.csv`: Cytoscape node table (`Node, Type, Psite`).
- `mapping_<model>.csv` and `mapping_<model>_.csv`: the two mapping tables with a `Kinetic_strength` column,
  for each ODE model (`Distributive`, `Successive`, `Random`) whose results file
  `<model>_results/<model>/<model>_results.xlsx` exists.

TFopt is a PhosKinTime module that is not part of this repository; its results file has to be provided.
The `mapping/` folder in the repository root is created when results are written, not on import.
"""
import os
from os.path import exists

import pandas as pd
from pathlib import Path
from config.logconf import LazyLogger

logger = LazyLogger(name=__name__)

ROOT = Path(__file__).resolve().parent.parent  # repository root
BASE = Path(__file__).parent  # …/processing
MAPPING = ROOT / "mapping"

def map_optimization_results(tf_file_path, kin_file_path, sheet_name='Alpha Values'):
    """Combine kinase-phosphosite and TF-mRNA weights into one table per (mRNA, phosphosite).

    From the TF results, keeps rows with `Value > 1e-3` and joins the TFs and their values per `mRNA` into
    comma-separated strings. From the kinase results, keeps rows with `Alpha > 1e-3`, renames `Gene` to `mRNA`
    and joins the kinases and their alphas per `(mRNA, Psite)`. The kinase table is then left-joined with the
    TF table on `mRNA`. A TF entry equal to the one in the row above is blanked for readability.

    Args:
        tf_file_path (str | Path): Excel file with TF-mRNA results (columns `mRNA`, `TF`, `Value`).
        kin_file_path (str | Path): Excel file with KinOpt results (columns `Gene`, `Psite`, `Kinase`, `Alpha`).
        sheet_name (str): Sheet to read from both files.

    Returns:
        pd.DataFrame: Columns `mRNA, Psite, Kinase, Kinase_strength, TF, TF_strength`.
    """
    # --- TF mapping ---
    tfopt_file = pd.ExcelFile(tf_file_path)
    df = pd.read_excel(tfopt_file, sheet_name=sheet_name)
    non_zero_df = df[df['Value'] > 1e-3]

    # Group TFs and their corresponding strengths for each mRNA
    tf_grouped = non_zero_df.groupby('mRNA').agg({
        'TF': lambda x: ', '.join(x.astype(str)),
        'Value': lambda x: ', '.join(map(str, x))
    }).reset_index().rename(columns={'Value': 'TF_strength'})

    # --- Kinase mapping ---
    kin_xls = pd.ExcelFile(kin_file_path)
    kin_df = pd.read_excel(kin_xls, sheet_name=sheet_name)
    kin_df = kin_df[kin_df['Alpha'] > 1e-3]

    # Rename for consistency
    kin_df = kin_df.rename(columns={'Gene': 'mRNA'})

    kin_grouped = kin_df.groupby(['mRNA', 'Psite']).agg({
        'Kinase': lambda x: ', '.join(x.astype(str)),
        'Alpha': lambda x: ', '.join(map(str, x))
    }).reset_index().rename(columns={'Alpha': 'Kinase_strength'})

    # --- Merge results ---
    merged_df = pd.merge(kin_grouped, tf_grouped, on='mRNA', how='left')

    # Hide repeated TF rows for readability
    merged_df['TF'] = merged_df['TF'].where(merged_df['TF'] != merged_df['TF'].shift(), '')
    merged_df['TF_strength'] = merged_df['TF_strength'].where(merged_df['TF_strength'] != merged_df['TF_strength'].shift(), '')

    return merged_df


def create_cytoscape_table(mapping_csv_path):
    """Build a Cytoscape edge table from a mapping CSV written from `map_optimization_results`.

    Each kinase in a row gives a `phosphorylates` edge from the kinase to the mRNA, carrying the row's phosphosite.
    Each TF gives a `regulates` edge from the TF to the mRNA with an empty phosphosite. Strengths are matched to
    kinases and TFs by position in their comma-separated lists.

    Args:
        mapping_csv_path (str | Path): CSV file with columns `mRNA, Psite, Kinase, Kinase_strength, TF,
            TF_strength`.

    Returns:
        pd.DataFrame: Columns `Source, Target, Interaction, Strength, Psite`; kinase edges first, then TF edges.
    """
    df = pd.read_csv(mapping_csv_path)

    kinase_tf_edges = []
    tf_mrna_edges = []

    for _, row in df.iterrows():
        mRNA = row["mRNA"]
        psite = row.get("Psite", "")

        # Kinase -> mRNA
        if pd.notna(row["Kinase"]):
            kin_strengths = str(row.get("Kinase_strength", "")).split(",")
            kinases = str(row["Kinase"]).split(",")
            for i, kinase in enumerate(kinases):
                strength = kin_strengths[i].strip() if i < len(kin_strengths) else ""
                kinase_tf_edges.append({
                    "Source": kinase.strip(),
                    "Target": mRNA.strip(),
                    "Interaction": "phosphorylates",
                    "Strength": strength,
                    "Psite": psite
                })

        # TF -> mRNA
        if pd.notna(row["TF"]):
            tf_strengths = str(row.get("TF_strength", "")).split(",")
            tfs = str(row["TF"]).split(",")
            for i, tf in enumerate(tfs):
                strength = tf_strengths[i].strip() if i < len(tf_strengths) else ""
                tf_mrna_edges.append({
                    "Source": tf.strip(),
                    "Target": mRNA.strip(),
                    "Interaction": "regulates",
                    "Strength": strength,
                    "Psite": ""
                })

    edge_df = pd.DataFrame(kinase_tf_edges + tf_mrna_edges)
    return edge_df

def add_kinetic_strength_columns(mapping_path, mapping__path, excel_path, suffix):
    """Add a `Kinetic_strength` column from ODE model results to both mapping tables.

    For a gene and phosphosite, the strength is the value in column `S<i>` (first row) of the sheet
    `<gene>_params`, where `i` is the 1-based position of the phosphosite among that gene's phosphosites in
    order of first appearance in the mapping table. Missing sheets, columns or sites give an empty value.
    Writes `mapping/mapping_<suffix>.csv` and `mapping/mapping_<suffix>_.csv`.

    Args:
        mapping_path (str | Path): Mapping table with columns `mRNA` and `Psite` (`mapping.csv`).
        mapping__path (str | Path): Edge table with columns `Target` and `Psite` (`mapping_.csv`).
        excel_path (str | Path): Excel file of ODE model results with one `<gene>_params` sheet per gene.
        suffix (str): Name added to the output file names, for example the model name.
    """
    mapping = pd.read_csv(mapping_path)
    mapping_ = pd.read_csv(mapping__path)
    all_sheets = pd.read_excel(excel_path, sheet_name=None)

    def build_psite_order(df, gene_col):
        """Return, per gene, its phosphosites in order of first appearance."""
        return df.groupby(gene_col)["Psite"].apply(lambda x: list(dict.fromkeys(x))).to_dict()

    def get_strength(gene, psite, psite_order):
        """Return the `S<i>` value for a gene and phosphosite, or None if it cannot be found."""
        sheet = all_sheets.get(f"{gene}_params")
        if sheet is None:
            return None
        try:
            idx = psite_order[gene].index(psite) + 1
            return sheet.at[0, f"S{idx}"] if f"S{idx}" in sheet.columns else None
        except Exception:
            return None

    def enrich(df, gene_col, psite_order):
        """Return a copy of `df` with the `Kinetic_strength` column added."""
        df = df.copy()
        df["Kinetic_strength"] = df.apply(lambda row: get_strength(row[gene_col], row["Psite"], psite_order), axis=1)
        return df

    order_map = build_psite_order(mapping, "mRNA")
    order_map_ = build_psite_order(mapping_, "Target")

    updated = enrich(mapping, "mRNA", order_map)
    updated_ = enrich(mapping_, "Target", order_map_)

    os.makedirs(MAPPING, exist_ok=True)
    updated.to_csv(ROOT / MAPPING / f"mapping_{suffix}.csv", index=False)
    updated_.to_csv(ROOT / MAPPING / f"mapping_{suffix}_.csv", index=False)

def generate_nodes(edge_df):
    """Build a Cytoscape node table from an edge table.

    Sources of `regulates` edges are typed `TF`; all other nodes, including the targets of `regulates` edges,
    are typed `Kinase`. A node keeps the type from the first edge it appears in. The phosphosites of
    `phosphorylates` edges are collected per target node.

    Args:
        edge_df (pd.DataFrame): Edge table with columns `Source, Target, Interaction, Psite`.

    Returns:
        pd.DataFrame: Columns `Node, Type, Psite`, with the sorted phosphosites joined by `", "`.
    """
    node_info = {}

    for _, row in edge_df.iterrows():
        src, tgt, interaction = row["Source"], row["Target"], row["Interaction"]
        psite = row.get("Psite", "")

        if interaction == "regulates":
            node_info.setdefault(src, {"Type": "TF", "Psite_set": set()})
            node_info.setdefault(tgt, {"Type": "Kinase", "Psite_set": set()})
        else:  # phosphorylates
            node_info.setdefault(src, {"Type": "Kinase", "Psite_set": set()})
            node_info.setdefault(tgt, {"Type": "Kinase", "Psite_set": set()})
            if psite:
                node_info[tgt]["Psite_set"].add(str(psite).strip())

    node_records = []
    for node, info in node_info.items():
        psite_list = sorted(info["Psite_set"])  # consistent order
        node_records.append({
            "Node": node,
            "Type": info["Type"],
            "Psite": ", ".join(psite_list) if psite_list else ""
        })

    return pd.DataFrame(node_records)


if __name__ == "__main__":
    os.makedirs(MAPPING, exist_ok=True)

    # TFopt (mRNA-TF) and KinOpt (kinase-phosphosite) result files
    tf_file_path = ROOT / "data" / "tfopt_results.xlsx"
    kin_file_path = ROOT / "data" / "kinopt_results.xlsx"

    mapped_df = map_optimization_results(tf_file_path, kin_file_path)

    mapped_df.to_csv('mapped_TF_mRNA_phospho.csv', index=False)

    # Create a Cytoscape-compatible edge table
    edge_table = create_cytoscape_table('mapped_TF_mRNA_phospho.csv')

    edge_table.to_csv('mapping_table.csv', index=False)

    # Generate nodes for Cytoscape
    nodes_df = generate_nodes(edge_table)

    nodes_df.to_csv('nodes.csv', index=False)

    # Move the files to the mapping folder
    os.rename('nodes.csv', ROOT / MAPPING / 'nodes.csv')
    os.rename('mapped_TF_mRNA_phospho.csv', ROOT / MAPPING / 'mapping.csv')
    os.rename('mapping_table.csv', ROOT / MAPPING / 'mapping_.csv')

    for mod in ["Distributive", "Successive", "Random"]:
        mod_path = ROOT / f"{mod}_results" / mod / f"{mod}_results.xlsx"
        if mod_path.exists():
            add_kinetic_strength_columns(
                mapping_path=ROOT / MAPPING / 'mapping.csv',
                mapping__path=ROOT / MAPPING / 'mapping_.csv',
                excel_path=mod_path,
                suffix=mod
            )

    logger.info(f"Mapping files for merging with ODE results & further use in Cytoscape")

    for suffix in ["Distributive", "Successive", "Random"]:
        for fname in [f"mapping_{suffix}.csv", f"mapping_{suffix}_.csv"]:
            fpath = ROOT / MAPPING / fname
            if fpath.exists():
                logger.info(f"{fpath.as_uri()}")

    for fpath in [ROOT / MAPPING / 'nodes.csv',
                  ROOT / MAPPING / 'mapping.csv',
                  ROOT / MAPPING / 'mapping_.csv']:
        logger.info(f"{fpath.as_uri()}")

# Note on genes missing from the mapping, for example PAK2:

""" 
PAK2 doesn't exist in CollectTRI (so also not in input4.csv) but it is  
in the GeneID column of the phospho interaction file. 
No mRNA-TF estimation is possible for PAK2.  
Hence, it is not included in the output mapped file for ODE modelling.
"""
