import csv
from collections import defaultdict

import numpy as np
import pandas as pd
import jax.numpy as jnp
from scipy.optimize import LinearConstraint
from scipy.sparse import csr_matrix
from typing import Tuple
from numpy.typing import NDArray

from kinopt.local.config.constants import INPUT2, INPUT1

from kinopt.local.config.logconf import setup_logger

logger = setup_logger()


PHOSPHOSITE_REGULATOR_MODE = "phosphosite_regulator_mode"
PROTEIN_REGULATOR_MODE = "protein_regulator_mode"
EMPTY_PSITE_MARKERS = {"", "nan", "none", "null", "na", "n/a", "<na>"}


def _time_columns(df):
    """Return x-prefixed time-series columns in numeric order."""
    cols = [c for c in df.columns if str(c).lower().startswith("x")]
    if not cols:
        raise ValueError("Input 1 must contain regulator time-series columns named x1, x2, ...")

    def key(col):
        suffix = str(col)[1:]
        return int(suffix) if suffix.isdigit() else suffix

    return sorted(cols, key=key)


def _clean_psite_value(value):
    """Normalize empty psite representations while preserving valid site labels."""
    if pd.isna(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() in EMPTY_PSITE_MARKERS else text


def infer_regulator_mode(full_df):
    """Infer whether input 1 contains regulator phosphosites or protein-level signals."""
    if full_df.empty:
        raise ValueError("Input 1 must contain at least one regulator time-series row.")
    if "Psite" not in full_df.columns:
        return PROTEIN_REGULATOR_MODE

    cleaned = full_df["Psite"].map(_clean_psite_value)
    has_site = cleaned.ne("")

    if has_site.all():
        return PHOSPHOSITE_REGULATOR_MODE
    if (~has_site).all():
        return PROTEIN_REGULATOR_MODE

    raise ValueError(
        "Mixed regulator psite rows detected in input 1. For automatic branching, "
        "input 1 must be either fully site-specific or fully baseline protein-level: "
        "the Psite column must be all non-empty or all empty/blank/NaN."
    )


def _parse_kinase_list(value):
    text = "" if pd.isna(value) else str(value).strip()
    if text.startswith("{") and text.endswith("}"):
        text = text[1:-1]
    kinases = [k.strip() for k in text.split(",") if k.strip()]
    if not kinases:
        raise ValueError("Each target protein-site row in input 2 must have at least one connected kinase/protein.")
    return kinases


def validate_inputs(full_df, interact_df, regulator_mode):
    """Validate shared input requirements before model construction."""
    required_input1 = {"GeneID"}
    missing_input1 = required_input1 - set(full_df.columns)
    if missing_input1:
        raise ValueError(f"Input 1 is missing required columns: {sorted(missing_input1)}")

    required_input2 = {"GeneID", "Psite", "Kinase"}
    missing_input2 = required_input2 - set(interact_df.columns)
    if missing_input2:
        raise ValueError(f"Input 2 is missing required columns: {sorted(missing_input2)}")

    time = _time_columns(full_df)
    if full_df[time].isna().any().any():
        raise ValueError("Input 1 contains empty regulator time-series values in x* columns.")

    for col in time:
        full_df[col] = pd.to_numeric(full_df[col], errors="raise")

    if "Psite" not in full_df.columns:
        full_df["Psite"] = ""
    full_df["GeneID"] = full_df["GeneID"].astype(str).str.strip()
    full_df["Psite"] = full_df["Psite"].map(_clean_psite_value)

    interact_df["GeneID"] = interact_df["GeneID"].astype(str).str.strip()
    interact_df["Psite"] = interact_df["Psite"].map(_clean_psite_value)
    interact_df["Kinase"] = interact_df["Kinase"].apply(_parse_kinase_list)

    missing_targets = []
    for _, row in interact_df.iterrows():
        gene = row["GeneID"]
        psite = row["Psite"]
        if regulator_mode == PHOSPHOSITE_REGULATOR_MODE:
            match = full_df[(full_df["GeneID"] == gene) & (full_df["Psite"] == psite)]
        else:
            match = full_df[full_df["GeneID"] == gene]
        if match.empty:
            missing_targets.append((gene, psite))
    if missing_targets:
        sample = ", ".join(f"{g}:{p}" for g, p in missing_targets[:5])
        raise ValueError(f"Target sites in input 2 are missing from input 1 time series: {sample}")

    input_genes = set(full_df["GeneID"])
    network_kinases = sorted({k for kinases in interact_df["Kinase"] for k in kinases})
    missing_kinases = [k for k in network_kinases if k not in input_genes]
    if missing_kinases:
        raise ValueError(
            "Kinases/proteins in the network are missing from regulator input 1: "
            + ", ".join(missing_kinases[:10])
        )

    if regulator_mode == PROTEIN_REGULATOR_MODE:
        missing_beta_sites = [
            k for k in network_kinases
            if interact_df.loc[interact_df["GeneID"] == k, "Psite"].map(_clean_psite_value).eq("").all()
        ]
        if missing_beta_sites:
            logger.info(
                "Scenario B: using a single protein-level beta placeholder for kinases without network-defined sites: %s",
                ", ".join(missing_beta_sites[:10]),
            )

    return time


def _build_P_initial(full_df, interact_df, regulator_mode=PHOSPHOSITE_REGULATOR_MODE):
    """Build target protein-site observations from input 1 and network edges."""
    time = _time_columns(full_df)
    P_initial = {}
    P_list = []

    for _, row in interact_df.iterrows():
        gene, psite, kinases = row['GeneID'], row['Psite'], row['Kinase']
        kinases = [k.strip() for k in kinases]
        if not kinases:
            raise ValueError(f"Target site {gene}:{psite} has no connected kinases/proteins in input 2.")

        if regulator_mode == PHOSPHOSITE_REGULATOR_MODE:
            match = full_df[(full_df['GeneID'] == gene) & (full_df['Psite'] == psite)]
        else:
            match = full_df[full_df['GeneID'] == gene]

        if match.empty:
            raise ValueError(f"Target site {gene}:{psite} is missing required time-series values in input 1.")

        ts = match.iloc[0][time].values.astype(np.float64)
        P_list.append(ts)
        P_initial[(gene, psite)] = {'Kinases': kinases, 'TimeSeries': ts}

    return P_initial, np.array(P_list, dtype=np.float64)


def _network_beta_sites(interact_df, kinase):
    sites = [
        _clean_psite_value(psite)
        for psite in interact_df.loc[interact_df['GeneID'] == kinase, 'Psite'].tolist()
    ]
    sites = [site for site in dict.fromkeys(sites) if site]
    return sites or ['protein_level']


def _build_K_data(full_df, interact_df, estimate_missing, regulator_mode=PHOSPHOSITE_REGULATOR_MODE):
    """Build regulator data for either site-specific or collapsed protein-level mode."""
    time = _time_columns(full_df)
    K_index = {}
    K_list = []
    beta_counts = {}

    for kinase in interact_df['Kinase'].explode().unique():
        kinase_df = full_df[full_df['GeneID'] == kinase]
        if kinase_df.empty:
            raise ValueError(f"Kinase/protein {kinase} from input 2 is missing from regulator input 1.")

        if regulator_mode == PHOSPHOSITE_REGULATOR_MODE:
            site_df = kinase_df[kinase_df['Psite'].map(_clean_psite_value).ne('')]
            if site_df.empty:
                raise ValueError(f"Scenario A requires phosphosite time series for kinase/protein {kinase}.")
            for _, row in site_df.iterrows():
                psite = _clean_psite_value(row['Psite'])
                ts = np.array(row[time].values, dtype=np.float64)
                idx = len(K_list)
                K_list.append(ts)
                K_index.setdefault(kinase, []).append((psite, ts))
                beta_counts[idx] = 1
        else:
            baseline = kinase_df.iloc[0]
            ts = np.array(baseline[time].values, dtype=np.float64)
            for psite in _network_beta_sites(interact_df, kinase):
                idx = len(K_list)
                K_list.append(ts)
                K_index.setdefault(kinase, []).append((psite, ts))
                beta_counts[idx] = 1

    if not K_list:
        raise ValueError("No regulator time-series rows could be constructed from input 1 and input 2.")

    return K_index, np.array(K_list, dtype=np.float64), beta_counts

def _convert_to_sparse(K_array):
    """
    Function to convert a dense array to sparse format.

    Args:
        K_array (ndarray): Dense array to be converted
    Returns:
        K_sparse (csr_matrix): Sparse matrix representation of the input array
        K_sparse.data (ndarray): Non-zero values of the sparse matrix
        K_sparse.indices (ndarray): Column indices of the non-zero values
        K_sparse.indptr (ndarray): Row pointer of the sparse matrix

    """
    K_sparse = csr_matrix(K_array)
    return K_sparse, K_sparse.data, K_sparse.indices, K_sparse.indptr


def _precompute_mappings(P_initial, K_index):
    """
    Function to precompute mappings for optimization.

    Args:
        P_initial (dict): Dictionary containing initial protein-kinase mapping
        K_index (dict): Dictionary containing kinase data
    Returns:
        unique_kinases (list): List of unique kinases
        gene_kinase_counts (ndarray): Array containing counts of kinases for each protein
        gene_alpha_starts (ndarray): Array containing starting indices for alpha parameters
        gene_kinase_idx (ndarray): Array containing indices of kinases for each protein
        total_alpha (int): Total number of alpha parameters
        kinase_beta_counts (ndarray): Array containing counts of beta parameters for each kinase
        kinase_beta_starts (ndarray): Array containing starting indices for beta parameters
    """

    # Extract unique kinases and their indices
    unique_kinases = sorted(list({k for key in P_initial for k in P_initial[key]['Kinases']}))
    # Create a mapping from kinase to index
    kinase_to_idx = {k: i for i, k in enumerate(unique_kinases)}
    # Number of protein groups
    n_gene = len(P_initial)
    # Initialize arrays for gene-kinase counts and alpha starts
    gene_kinase_counts = np.empty(n_gene, dtype=np.int32)
    # Initialize arrays for gene-kinase indices and total alpha
    gene_alpha_starts = np.empty(n_gene, dtype=np.int32)
    # Initialize a list to hold gene-kinase indices
    gene_kinase_idx_list = []
    # Initialize a variable to hold the cumulative count of kinases
    cum = 0
    # Iterate through the initial protein-kinase mapping
    for i, key in enumerate(P_initial.keys()):
        # Extract the kinases for the current protein
        kinases = P_initial[key]['Kinases']
        # Map the kinases to their indices
        count = len(kinases)
        # Store the count of kinases for the current protein
        gene_kinase_counts[i] = count
        # Store the cumulative count of kinases for the current protein
        gene_alpha_starts[i] = cum
        # Store the indices of the kinases for the current protein
        for k in kinases:
            gene_kinase_idx_list.append(kinase_to_idx[k])
        # Update the cumulative count of kinases
        cum += count
    # Convert the list of gene-kinase indices to a numpy array
    gene_kinase_idx = np.array(gene_kinase_idx_list, dtype=np.int32)
    # Store the total number of alpha parameters
    total_alpha = cum

    # Initialize arrays for kinase beta counts and starts
    n_kinase = len(unique_kinases)
    # Initialize arrays for kinase beta counts and starts
    kinase_beta_counts = np.empty(n_kinase, dtype=np.int32)
    kinase_beta_starts = np.empty(n_kinase, dtype=np.int32)
    # Cumulative count of kinases - phosphorylation sites
    cum = 0
    # Iterate through the unique kinases
    for i, k in enumerate(unique_kinases):
        # Count the number of phosphorylation sites for the current kinase
        cnt = len(K_index[k]) if k in K_index else 0
        # Store the count of phosphorylation sites for the current kinase
        kinase_beta_counts[i] = cnt
        # Store the cumulative count of phosphorylation sites for the current kinase
        kinase_beta_starts[i] = cum
        # Store the indices of the phosphorylation sites for the current kinase
        cum += cnt

    return (unique_kinases, gene_kinase_counts, gene_alpha_starts, gene_kinase_idx, total_alpha,
            kinase_beta_counts, kinase_beta_starts)


def _init_parameters(
        total_alpha: int,
        lb: float,
        ub: float,
        kinase_beta_counts: list[int],
        learn_beta: bool = True,
        gene_kinase_counts: list[int] | None = None,
) -> Tuple[NDArray[np.float64], list[tuple[float, float]]]:
    """
    Function to initialize parameters for optimization.

    Args:
        total_alpha (int): Total number of alpha parameters
        lb (float): Lower bound for beta parameters
        ub (float): Upper bound for beta parameters
        kinase_beta_counts (list[int]): List of counts of beta parameters for each kinase

    Returns:
        params_initial (ndarray): Initial parameters for optimization
        bounds (list[tuple]): Bounds for the parameters

    """
    n_beta = int(sum(kinase_beta_counts)) if learn_beta else 0
    bounds = [(0.0, 1.0)] * total_alpha + [(lb, ub)] * n_beta
    alpha_initial: NDArray[np.float64] = np.ones(total_alpha, dtype=np.float64)

    if gene_kinase_counts is not None:
        alpha_start = 0
        for count in gene_kinase_counts:
            count = int(count)
            alpha_initial[alpha_start:alpha_start + count] = 1.0 / count
            alpha_start += count

    beta_initial: NDArray[np.float64]
    if learn_beta:
        beta_initial = []
        for count in kinase_beta_counts:
            count = int(count)
            if count <= 0:
                continue
            beta_initial.extend([1.0 / count] * count)
        beta_initial = np.asarray(beta_initial, dtype=np.float64)
    else:
        beta_initial = np.empty(0, dtype=np.float64)

    params_initial: NDArray[np.float64] = np.concatenate([alpha_initial, beta_initial])
    return params_initial, bounds


def _compute_time_weights(P_array, loss_type):
    """
    Function to compute time weights for optimization.

    Args:
        P_array (ndarray): Array containing phosphorylation data
        loss_type (str): Type of loss function to use
    Returns:
        t_max (int): Maximum time points
        P_dense (ndarray): Dense matrix of phosphorylation data
        time_weights (ndarray): Weights for time points
    """
    t_max = P_array.shape[1]
    P_dense = P_array.astype(np.float64)
    if loss_type == "weighted":
        time_weights = np.empty(t_max, dtype=np.float64)
        for t in range(t_max):
            var_t = np.var(P_dense[:, t])
            time_weights[t] = 1.0 / (var_t + 1e-8)
    else:
        time_weights = np.ones(t_max, dtype=np.float64)
    return t_max, P_dense, time_weights


def _eq_constraint(s, c):
    """
    Function to create an equality constraint for optimization.

    Args:
        s (int): Start index for the constraint
        c (int): Count of parameters for the constraint
    """

    def f(p):
        """
        Function to compute the equality constraint for optimization.

        Args:
            p (ndarray): Parameters for optimization
        Returns:
            float: Computed equality constraint value
        """
        return jnp.sum(p[s: s + c]) - 1

    return f


def _build_constraints(opt_method, gene_kinase_counts, unique_kinases, total_alpha, kinase_beta_counts, n_params, learn_beta=True):
    """
    Function to build constraints for optimization.

    Args:
        opt_method (str): Optimization method to use
        gene_kinase_counts (list[int]): List of counts of kinases for each gene
        unique_kinases (list): List of unique kinases
        total_alpha (int): Total number of alpha parameters
        kinase_beta_counts (list[int]): List of counts of beta parameters for each kinase
        n_params (int): Total number of parameters
    Returns:
        list[LinearConstraint]: List of linear constraints for optimization
        list[dict]: List of equality constraints for optimization
    """
    if opt_method == "trust-constr":
        n_alpha = len(gene_kinase_counts)
        n_beta = len(unique_kinases) if learn_beta else 0
        total = n_alpha + n_beta
        A = np.zeros((total, n_params))
        row = 0
        alpha_start = 0
        for count in gene_kinase_counts:
            A[row, alpha_start:alpha_start + count] = 1.0
            row += 1
            alpha_start += count
        if learn_beta:
            beta_start = total_alpha
            for k in range(len(unique_kinases)):
                cnt = kinase_beta_counts[k]
                A[row, beta_start:beta_start + cnt] = 1.0
                row += 1
                beta_start += cnt
        return [LinearConstraint(A, lb=1, ub=1)]
    else:
        cons = []
        alpha_start = 0
        for count in gene_kinase_counts:
            cons.append({
                'type': 'eq',
                'fun': _eq_constraint(alpha_start, count)
            })
            alpha_start += count

        if learn_beta:
            beta_start = total_alpha
            for bc in kinase_beta_counts:
                cons.append({
                    'type': 'eq',
                    'fun': _eq_constraint(beta_start, bc)
                })
                beta_start += bc

        return cons


def load_geneid_to_psites(input1_path=INPUT1):
    """
    Load the geneid to psite mapping from a CSV file.

    Args:
        input1_path (str): Path to the input CSV file containing geneid and psite information.
    Returns:
        defaultdict: A dictionary mapping geneid to a set of psites.
    """
    geneid_psite_map = defaultdict(set)
    with open(input1_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            geneid = row['GeneID'].strip()
            psite = row['Psite'].strip()
            if geneid and psite:
                geneid_psite_map[geneid].add(psite)
    return geneid_psite_map


def get_unique_kinases(input2_path=INPUT2):
    """
    Extract unique kinases from the input CSV file.

    Args:
        input2_path (str): Path to the input CSV file containing kinase information.
    Returns:
        set: A set of unique kinases.
    """
    kinases = set()
    with open(input2_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            kinase_raw = row['Kinase'].strip()
            # Remove surrounding curly braces if present
            if kinase_raw.startswith("{") and kinase_raw.endswith("}"):
                kinase_raw = kinase_raw[1:-1]
            # Split if it's a list like {KIN1,KIN2}
            for k in kinase_raw.split(","):
                k = k.strip()
                if k:
                    kinases.add(k)
    return kinases


def check_kinases():
    """
    Check if kinases in input2.csv are present in input1.csv and log the results.
    """
    geneid_to_psites = load_geneid_to_psites()
    kinases = get_unique_kinases()

    logger.info("--- Kinase Check in input1.csv ---")
    for kinase in sorted(kinases):
        if kinase in geneid_to_psites:
            psites = sorted(geneid_to_psites[kinase])
            logger.info(f"{kinase}: Found, Psites in input1 -> {psites}")
        else:
            logger.info(f"{kinase}: Missing")

    logger.info("--- Summary ---")
    found = sum(1 for k in kinases if k in geneid_to_psites)
    missing = len(kinases) - found
    logger.info(f"Total unique kinases: {len(kinases)}")
    logger.info(f"Found: {found}")
    logger.info(f"Missing: {missing}")
