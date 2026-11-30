"""Inputs that cannot be mapped to a series raise errors instead of reusing or misaligning series."""
import pytest

from test_k1_kinase_ordering import INPUT2_ROWS, _full_df, _interact_df
from kinopt.local.optcon import build_K_data, build_P_initial


def test_site_without_input1_row_raises():
    rows = INPUT2_ROWS + [("SUB9", "S_99", ["AK"])]  # not first: the old code reused the previous site's series
    with pytest.raises(ValueError, match="SUB9.*S_99"):
        build_P_initial(_full_df(), _interact_df(rows))


def test_duplicate_site_rows_raise():
    rows = INPUT2_ROWS + [("SUB1", "S_10", ["MK"])]
    with pytest.raises(ValueError, match="SUB1.*S_10"):
        build_P_initial(_full_df(), _interact_df(rows))


def test_kinase_without_input1_series_raises_when_estimating_missing():
    rows = INPUT2_ROWS + [("SUB2", "S_20b", ["NOPE"])]
    with pytest.raises(ValueError, match="NOPE"):
        build_K_data(_full_df(), _interact_df(rows), True)
