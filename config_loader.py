"""Read KinOpt settings from `config.toml`.

`load` returns the settings of one section (for example `[kinopt]`) merged with one of its modes, plus the
`[paths]` table and the project root. `ensure_dirs` creates the folders named in `[paths]`.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

try:
    import tomllib  # py>=3.11
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # py<3.11


def _project_root(start: Path | None = None) -> Path:
    """Find the project root, the first folder upwards that contains `config.toml`.

    Walks upwards from `start` first (in a checkout this finds the repository), then from the working directory
    (for an installed package run from a project folder).

    Args:
        start: Folder to start the first walk from. If None, the folder of this module is used.

    Returns:
        The first folder found that contains `config.toml`.

    Raises:
        FileNotFoundError: Neither walk finds a `config.toml`.
    """
    start = Path(start or Path(__file__).resolve().parent).resolve()
    cwd = Path.cwd().resolve()
    for base in (start, cwd):
        for p in [base, *base.parents]:
            if (p / "config.toml").is_file():
                return p
    raise FileNotFoundError(
        f"No config.toml found above {start} or above the working directory {cwd}. "
        "Run KinOpt from a project folder that contains config.toml (see the KinOpt repository for a template)."
    )


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge two dictionaries recursively; values in `override` take precedence.

    Nested dictionaries present in both are merged; any other value in `override` replaces the one in `base`.
    Neither input is modified.

    Args:
        base: Dictionary with the default values.
        override: Dictionary with the values that take precedence. None is treated as empty.

    Returns:
        A new merged dictionary.
    """
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


@lru_cache(maxsize=8)
def load(mode: str, section: str) -> dict[str, Any]:
    """Load one section of `config.toml`, merged with the settings of one mode.

    Reads `[<section>]` and deep-merges `[<section>.modes.<mode>]` over it. Results are cached per
    `(mode, section)`, so later changes to the file are not seen within the same process.

    Args:
        mode: Mode name under `<section>.modes`, for example `"local"`.
        section: Top-level table name, for example `"kinopt"`.

    Returns:
        The merged settings. The `modes` table itself is kept, and two keys are added: `_paths` (the `[paths]`
        table) and `_root` (the project root as a string).

    Raises:
        FileNotFoundError: No `config.toml` is found (see `_project_root`).
    """
    root = _project_root()
    with (root / "config.toml").open("rb") as f:
        raw = tomllib.load(f)

    base = raw.get(section, {}) or {}
    modes = (base.get("modes", {}) or {})
    merged = _deep_merge(base, modes.get(mode, {}))

    merged["_paths"] = raw.get("paths", {}) or {}
    merged["_root"] = str(root)

    return merged


def ensure_dirs() -> None:
    """Create the data, results, logs and ODE data folders named in `[paths]` of `config.toml`.

    Paths are relative to the project root. Defaults: `data_dir="data"`, `results_dir="results"`,
    `logs_dir="results/logs"`, `ode_data_dir="data"`. Existing folders are left as they are.

    Raises:
        FileNotFoundError: No `config.toml` is found (see `_project_root`).
    """
    root = _project_root()
    with (root / "config.toml").open("rb") as f:
        raw = tomllib.load(f)

    paths = raw.get("paths", {}) or {}

    data_dir = paths.get("data_dir", "data")
    results_dir = paths.get("results_dir", "results")
    logs_dir = paths.get("logs_dir", "results/logs")
    ode_data_dir = paths.get("ode_data_dir", "data")

    (root / data_dir).mkdir(parents=True, exist_ok=True)
    (root / results_dir).mkdir(parents=True, exist_ok=True)
    (root / logs_dir).mkdir(parents=True, exist_ok=True)
    (root / ode_data_dir).mkdir(parents=True, exist_ok=True)
