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


def test_v0_11_0_notes_list_breaking_changes_and_new_features():
    text = (NOTES.parent / "v0.11.0.md").read_text()
    sections = dict(re.findall(r"^## (.+?)\n(.*?)(?=^## |\Z)", text, re.M | re.S))
    breaking, new = sections.get("Breaking changes", ""), sections.get("New", "")
    for needle in ("scripts/", "app/", "kinopt-app", "plotting", "kinopt.optimality.KKT", "Objective (weighted)",
                   "SSE", 'prediction_transform` is now `"none"`', "0.153191", "accepted", "1e-5", "time_points",
                   "0.151295", "R² 0.712", "36/36", "64 of 64"):
        assert needle in breaking, needle
    for needle in ("kinopt-app", "run bundle", "Use cases", "prediction_transform", "KKT", "SLSQP", "kinopt bundle"):
        assert needle in new, needle
