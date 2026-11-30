"""The 0.10.0 release notes list the breaking changes."""
import re
from pathlib import Path

NOTES = Path(__file__).resolve().parents[1] / "release-notes" / "v0.10.0.md"


def test_breaking_changes_section_names_every_breaking_change():
    text = NOTES.read_text()
    match = re.search(r"^## Breaking changes\n(.*?)(?=^## )", text, re.M | re.S)
    assert match, "no '## Breaking changes' section"
    section = match.group(1)
    for needle in ("results_dir/kinopt_results.xlsx", "General/", "--mode", "--conf", "`all`", "trust-constr",
                   "kinopt.optimality.checks", "kinopt.optimality.KKT", "scipy-slsqp", "n_starts = 64",
                   "jitter_scale = 0.10", "processing.cleanup", "parse_args"):
        assert needle in section, needle
