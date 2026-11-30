"""A small synthetic example project, shipped with KinOpt, for trying the command line, the library and the GUI.

``write_example(folder)`` (or ``kinopt example <folder>``) writes ``data/input1.csv`` (time series of three kinases
ZK, AK, MK and three substrates), ``data/input2.csv`` (four sites and their kinases) and a ``config.toml`` with few
starts, so a full run takes seconds. The values are random numbers in [0.5, 2]; they illustrate the file formats,
not biology. No data file is shipped: the values are generated from a fixed seed.
"""
from __future__ import annotations

from pathlib import Path

_CONFIG = """# KinOpt example project (written by `kinopt example`). Every setting not given here has its default.
[paths]
data_dir    = "data"
results_dir = "results"

[kinopt]
input1   = "input1.csv"
input2   = "input2.csv"
out_file = "kinopt_results.xlsx"
n_starts = {n_starts}
jitter_scale = 0.10
start_seed = 20260115
prediction_transform = "clip"

[kinopt.modes.local]
method = "scipy-slsqp"
loss_type = "weighted"
lower_bound = -4
upper_bound = 4
"""


#: Synthetic proteins: kinases ZK, AK, MK and substrates SUB1-SUB3. Psite None is a protein row.
_SERIES_ROWS = [("ZK", None), ("ZK", "S_1"), ("ZK", "T_2"), ("AK", None), ("MK", None), ("MK", "Y_5"),
                ("SUB1", "S_10"), ("SUB2", "S_20"), ("SUB3", "T_30")]
_SITES = [("SUB1", "S_10", "ZK,AK"), ("SUB2", "S_20", "MK"), ("SUB3", "T_30", "AK,MK,ZK"), ("ZK", "S_1", "MK")]
_SEED = 7


def example_tables():
    """Generate the example's input tables (no data files are shipped: the values are drawn from a fixed seed).

    Returns:
        tuple[DataFrame, DataFrame]: ``(input1, input2)``; input1 values are uniform in [0.5, 2].
    """
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(_SEED)
    cols = [f"x{i}" for i in range(1, 15)]
    input1 = pd.DataFrame([{"GeneID": g, "Psite": p, **dict(zip(cols, rng.uniform(0.5, 2.0, size=len(cols))))}
                           for g, p in _SERIES_ROWS])
    input2 = pd.DataFrame([{"GeneID": g, "Psite": p, "Kinase": "{" + k + "}"} for g, p, k in _SITES])
    return input1, input2


def example_inputs(folder) -> dict:
    """Write the example's input1.csv and input2.csv into ``folder``.

    Args:
        folder (str | Path): Folder to write to (created).

    Returns:
        dict[str, Path]: ``input1`` and ``input2``.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    input1, input2 = example_tables()
    paths = {"input1": folder / "input1.csv", "input2": folder / "input2.csv"}
    input1.to_csv(paths["input1"], index=False)
    input2.to_csv(paths["input2"], index=False)
    return paths


def write_example(folder, n_starts: int = 4) -> Path:
    """Write the example project into ``folder``: ``config.toml``, ``data/input1.csv`` and ``data/input2.csv``.

    Args:
        folder (str | Path): Project folder (created; existing files are not overwritten).
        n_starts (int): Multistart starts in the example's config.toml.

    Returns:
        Path: The config.toml.

    Raises:
        FileExistsError: The folder already contains one of the files.
    """
    folder = Path(folder)
    names = ["config.toml", "data/input1.csv", "data/input2.csv"]
    existing = [n for n in names if (folder / n).exists()]
    if existing:
        raise FileExistsError(f"{folder} already contains {', '.join(existing)}")
    example_inputs(folder / "data")
    (folder / "config.toml").write_text(_CONFIG.format(n_starts=int(n_starts)))
    return folder / "config.toml"
