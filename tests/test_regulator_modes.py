import numpy as np
import pandas as pd
import pytest

from kinopt.local.optcon.construct import (
    PHOSPHOSITE_REGULATOR_MODE,
    PROTEIN_REGULATOR_MODE,
    _build_K_data,
    _build_P_initial,
    _build_constraints,
    _init_parameters,
    _precompute_mappings,
    infer_regulator_mode,
    validate_inputs,
)
from kinopt.local.utils.params import extract_parameters


TIME = {f"x{i}": float(i) for i in range(1, 15)}


def _network():
    return pd.DataFrame(
        [
            {"GeneID": "TAR", "Psite": "S1", "Kinase": "{KIN1,KIN2}"},
            {"GeneID": "KIN1", "Psite": "Y1", "Kinase": "{KIN2}"},
            {"GeneID": "KIN2", "Psite": "S2", "Kinase": "{KIN1}"},
        ]
    )


def _site_input():
    rows = []
    for gene, psite, scale in [("TAR", "S1", 1.0), ("KIN1", "Y1", 2.0), ("KIN2", "S2", 3.0)]:
        row = {"GeneID": gene, "Psite": psite}
        row.update({k: v * scale for k, v in TIME.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def _protein_input():
    rows = []
    for gene, scale in [("TAR", 1.0), ("KIN1", 2.0), ("KIN2", 3.0)]:
        row = {"GeneID": gene, "Psite": ""}
        row.update({k: v * scale for k, v in TIME.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def _prepared(full_df):
    interactions = _network()
    mode = infer_regulator_mode(full_df)
    validate_inputs(full_df, interactions, mode)
    p_initial, p_array = _build_P_initial(full_df, interactions, regulator_mode=mode)
    k_index, k_array, _ = _build_K_data(full_df, interactions, estimate_missing=True, regulator_mode=mode)
    unique_kinases, gene_counts, gene_starts, gene_idx, total_alpha, beta_counts, beta_starts = _precompute_mappings(
        p_initial, k_index
    )
    return mode, p_initial, unique_kinases, gene_counts, total_alpha, beta_counts, k_index


def test_scenario_a_detection_non_empty_psites():
    assert infer_regulator_mode(_site_input()) == PHOSPHOSITE_REGULATOR_MODE


def test_scenario_b_detection_empty_psites():
    assert infer_regulator_mode(_protein_input()) == PROTEIN_REGULATOR_MODE


def test_mixed_psites_raise_clear_error():
    df = _site_input()
    df.loc[1, "Psite"] = ""
    with pytest.raises(ValueError, match="input 1 must be either fully site-specific or fully baseline protein-level"):
        infer_regulator_mode(df)


def test_scenario_a_parameter_vector_learns_alpha_and_beta():
    mode, _, _, gene_counts, total_alpha, beta_counts, _ = _prepared(_site_input())
    params, bounds = _init_parameters(total_alpha, -4.0, 4.0, beta_counts, learn_beta=True, gene_kinase_counts=gene_counts)
    assert mode == PHOSPHOSITE_REGULATOR_MODE
    assert len(params) == total_alpha + int(sum(beta_counts))
    assert len(bounds) == len(params)


def test_scenario_b_parameter_vector_optimizes_alpha_only_and_fixed_uniform_beta_output():
    mode, p_initial, unique_kinases, gene_counts, total_alpha, beta_counts, k_index = _prepared(_protein_input())
    params, bounds = _init_parameters(total_alpha, -4.0, 4.0, beta_counts, learn_beta=False, gene_kinase_counts=gene_counts)
    fixed_beta = np.concatenate([np.repeat(1.0 / int(c), int(c)) for c in beta_counts])
    _, beta_values = extract_parameters(
        p_initial, gene_counts, total_alpha, unique_kinases, k_index, params,
        fixed_beta_values=fixed_beta, beta_status="fixed_uniform"
    )
    assert mode == PROTEIN_REGULATOR_MODE
    assert len(params) == total_alpha
    assert len(bounds) == total_alpha
    assert all(v["beta_status"] == "fixed_uniform" for v in beta_values.values())


def test_alpha_and_beta_constraints_from_initialization_are_satisfied():
    _, _, _, gene_counts, total_alpha, beta_counts, _ = _prepared(_site_input())
    params, _ = _init_parameters(total_alpha, -4.0, 4.0, beta_counts, learn_beta=True, gene_kinase_counts=gene_counts)
    alpha_start = 0
    for count in gene_counts:
        assert np.isclose(params[alpha_start:alpha_start + count].sum(), 1.0)
        assert np.all((params[alpha_start:alpha_start + count] >= 0.0) & (params[alpha_start:alpha_start + count] <= 1.0))
        alpha_start += count
    beta_start = total_alpha
    for count in beta_counts:
        beta = params[beta_start:beta_start + count]
        assert np.isclose(beta.sum(), 1.0)
        assert np.all((beta >= -4.0) & (beta <= 4.0))
        beta_start += count


def test_output_table_columns_for_both_modes():
    mode_a, p_initial_a, unique_a, gene_counts_a, total_alpha_a, beta_counts_a, k_index_a = _prepared(_site_input())
    params_a, _ = _init_parameters(total_alpha_a, -4.0, 4.0, beta_counts_a, True, gene_counts_a)
    alpha_a, beta_a = extract_parameters(p_initial_a, gene_counts_a, total_alpha_a, unique_a, k_index_a, params_a)
    alpha_table = pd.DataFrame([
        {"target_protein": g, "target_psite": p, "kinase_or_protein": k, "alpha": v}
        for (g, p), kinases in alpha_a.items() for k, v in kinases.items()
    ])
    beta_table = pd.DataFrame([
        {"kinase_or_protein": k, "kinase_psite": p, "beta": v}
        for (k, p), v in beta_a.items()
    ])
    assert set(alpha_table.columns) == {"target_protein", "target_psite", "kinase_or_protein", "alpha"}
    assert set(beta_table.columns) == {"kinase_or_protein", "kinase_psite", "beta"}

    mode_b, p_initial_b, unique_b, gene_counts_b, total_alpha_b, beta_counts_b, k_index_b = _prepared(_protein_input())
    params_b, _ = _init_parameters(total_alpha_b, -4.0, 4.0, beta_counts_b, False, gene_counts_b)
    fixed_beta = np.concatenate([np.repeat(1.0 / int(c), int(c)) for c in beta_counts_b])
    _, beta_b = extract_parameters(
        p_initial_b, gene_counts_b, total_alpha_b, unique_b, k_index_b, params_b,
        fixed_beta_values=fixed_beta, beta_status="fixed_uniform"
    )
    beta_table_b = pd.DataFrame([
        {"kinase_or_protein": k, "kinase_psite": p, "beta": v["beta"], "beta_status": v["beta_status"]}
        for (k, p), v in beta_b.items()
    ])
    assert set(beta_table_b.columns) == {"kinase_or_protein", "kinase_psite", "beta", "beta_status"}
    assert mode_a == PHOSPHOSITE_REGULATOR_MODE
    assert mode_b == PROTEIN_REGULATOR_MODE
