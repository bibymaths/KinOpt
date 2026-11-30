"""Maintenance: current (Node 24) majors of the GitHub Actions, no kinopt.evol in AGENTS.md, name disambiguation."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DISAMBIGUATION = ("KinOpt (kinase–substrate network optimisation for phosphoproteomics; not the chemical-kinetics "
                  "package of the same name)")
CURRENT = {"actions/checkout": "v7", "actions/upload-artifact": "v7", "actions/download-artifact": "v8",
           "prefix-dev/setup-pixi": "v0.11.3"}


def test_actions_use_current_majors():
    uses = []
    for wf in (ROOT / ".github" / "workflows").glob("*.yml"):
        uses += re.findall(r"uses:\s*([\w.-]+/[\w.-]+)@(\S+)", wf.read_text())
    seen = {}
    for action, ref in uses:
        if action in CURRENT:
            seen.setdefault(action, set()).add(ref)
    assert seen == {a: {v} for a, v in CURRENT.items()}, seen


def test_agents_md_has_no_kinopt_evol():
    text = (ROOT / "AGENTS.md").read_text()
    assert "kinopt/evol" not in text and "kinopt.evol" not in text


def test_disambiguation_in_readme_and_zenodo_metadata():
    assert DISAMBIGUATION in (ROOT / "README.md").read_text()
    assert DISAMBIGUATION in json.loads((ROOT / ".zenodo.json").read_text())["description"]
