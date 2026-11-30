"""Pixi environments: no unused ones (#14: the viz environment served only the app and scripts removed in 0.11.0)."""
import tomllib
from pathlib import Path

PIXI = tomllib.loads((Path(__file__).resolve().parents[1] / "pixi.toml").read_text())


def test_environments():
    envs = PIXI["environments"]
    assert set(envs) == {"default", "dev", "docs", "full", "publish"}
    assert envs["full"]["features"] == ["dev", "docs"]


def test_no_viz_feature():
    assert "viz" not in PIXI.get("feature", {})
