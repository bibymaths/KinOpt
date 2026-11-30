"""Time points come only from the configuration: the source code holds no default time grid."""
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [p for d in ("kinopt", "processing", "config") for p in (ROOT / d).rglob("*.py")] + [ROOT / "config_loader.py"]


def test_no_time_grid_in_the_source():
    pattern = re.compile(r"DEFAULT_TIME_POINTS|\b960(\.0)?\b|0\.5,\s*0\.75")
    hits = [f"{p.relative_to(ROOT)}:{i}" for p in SOURCES for i, line in enumerate(p.read_text().splitlines(), 1)
            if pattern.search(line)]
    assert not hits, hits


def test_run_config_requires_time_points():
    from kinopt import api
    with pytest.raises(TypeError):
        api.RunConfig(input1="a.csv", input2="b.csv", results_dir="r")


def test_load_config_requires_time_points(tmp_path):
    from kinopt import api
    from test_api import write_project
    proj = write_project(tmp_path)
    text = (proj / "config.toml").read_text()
    text = re.sub(r"time_points\s*=\s*\[[^\]]*\]", "", text, flags=re.S)
    (proj / "config.toml").write_text(text)
    with pytest.raises(ValueError, match="time_points"):
        api.load_config(proj / "config.toml")


def test_analysis_functions_require_time_points():
    from kinopt.analysis import auc, time_windows
    with pytest.raises(TypeError):
        auc([1.0, 2.0])
    with pytest.raises(TypeError):
        time_windows()
    assert auc([1.0, 1.0], [0.0, 2.0]) == pytest.approx(1.0)


def test_example_config_carries_the_time_points(tmp_path):
    import tomllib
    from kinopt.examples import write_example
    cfg = tomllib.loads(write_example(tmp_path / "p").read_text())
    tp = cfg["kinopt"]["time_points"]
    assert len(tp) == 14 and tp == sorted(tp)


def test_gui_defaults_come_from_the_config_file(tmp_path):
    from kinopt.app.backend import Session
    from kinopt.examples import write_example
    import tomllib
    cfg_file = write_example(tmp_path / "p")
    tp = tomllib.loads(cfg_file.read_text())["kinopt"]["time_points"]
    with_cfg = Session(tmp_path / "w1", config=cfg_file)
    assert with_cfg.defaults()["values"]["time_points"] == [float(t) for t in tp]
    assert with_cfg.run_config({}).time_points == [float(t) for t in tp]
    without = Session(tmp_path / "w2", config=None)
    assert without.defaults()["values"]["time_points"] is None
    with pytest.raises(ValueError, match="time_points"):
        without.run_config({})
    assert without.run_config({"time_points": [0, 1]}).time_points == [0.0, 1.0]
