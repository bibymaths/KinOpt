"""KinOpt's Zenodo DOI is in CITATION.cff and the README badge (concept DOI: all versions)."""
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
ROOT = Path(__file__).resolve().parents[1]
CONCEPT_DOI = "10.5281/zenodo.24676890"
V0_10_0_DOI = "10.5281/zenodo.24676891"


def test_citation_cff_has_the_doi():
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    assert cff["doi"] == CONCEPT_DOI
    assert {"type": "doi", "value": V0_10_0_DOI, "description": "KinOpt 0.10.0"} in cff["identifiers"]


def test_readme_has_the_doi_badge():
    readme = (ROOT / "README.md").read_text()
    assert f"https://zenodo.org/badge/DOI/{CONCEPT_DOI}.svg" in readme
    assert f"https://doi.org/{CONCEPT_DOI}" in readme
    assert "DOI badge: added after" not in readme
