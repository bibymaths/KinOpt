"""main() copies the workbook into ode_data_dir only when --copy_to_ode_data_dir is given."""
import sys

import pytest

from kinopt.local.config.constants import parse_args
from kinopt.local.utils.iodata import copy_workbook_to_ode_data_dir


@pytest.mark.parametrize("argv, expected", [([], False), (["--copy_to_ode_data_dir"], True)])
def test_copy_flag_defaults_to_off(monkeypatch, argv, expected):
    monkeypatch.setattr(sys, "argv", ["kinopt"] + argv)
    assert parse_args()[-1] is expected


def test_workbook_not_copied_unless_requested(tmp_path):
    out = tmp_path / "out" / "kinopt_results.xlsx"
    out.parent.mkdir()
    out.write_bytes(b"new")
    ode = tmp_path / "data"
    ode.mkdir()
    (ode / out.name).write_bytes(b"existing")

    assert copy_workbook_to_ode_data_dir(out, ode, requested=False) is None
    assert (ode / out.name).read_bytes() == b"existing"

    assert copy_workbook_to_ode_data_dir(out, ode, requested=True) == ode / out.name
    assert (ode / out.name).read_bytes() == b"new"
