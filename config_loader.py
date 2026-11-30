"""Read KinOpt settings from `config.toml`.

`load` returns the settings of one section (for example `[kinopt]`) merged with one of its modes, plus the
`[paths]` table and the project root. `ensure_dirs` creates the folders named in `[paths]`.

`PhosKinConfig` and `load_config_toml` are carried over from PhosKinTime. They read a `[networkmodel]` section
that KinOpt's `config.toml` does not contain, so they return the built-in defaults; KinOpt modules do not use them.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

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

# PhosKinTime global network model configuration, kept from PhosKinTime. It reads the [networkmodel]
# section, which KinOpt does not use.

@dataclass(frozen=True)
class PhosKinConfig:
    """Settings of the PhosKinTime global network model, as read by `load_config_toml`.

    Fields cover input files (`kinase_net`, `tf_net`, `ms_data`, `rna_data`, `phospho_data`,
    `kinopt_results`, `tfopt_results`), time points, parameter bounds, the model name, ODE solver tolerances,
    optimizer and loss settings, regularization weights, data scaling and weighting, sensitivity analysis, and
    metadata. The field `sensitvity_top_curves` is spelled this way in the code.
    """

    kinase_net: str | Path
    tf_net: str | Path
    ms_data: str | Path
    rna_data: str | Path
    phospho_data: str | Path | None
    kinopt_results: str | Path
    tfopt_results: str | Path

    normalize_fc_steady: bool
    use_initial_condition_from_data: bool

    time_points_prot: np.ndarray
    time_points_rna: np.ndarray
    time_points_phospho: np.ndarray

    bounds_config: dict[str, tuple[float, float]]
    model: str

    use_custom_solver: bool
    ode_abs_tol: float
    ode_rel_tol: float
    ode_max_steps: int

    loss_mode: int
    maximum_iterations: int
    population_size: int
    seed: int
    cores: int
    refine: bool
    num_refine: int

    regularization_rna: float
    regularization_lambda: float
    regularization_phospho: float
    regularization_protein: float

    results_dir: str | Path

    app_name: str = "Phoskintime-Global"
    version: str = "0.1.0"
    parent_package: str = "phoskintime"
    citation: str = ""
    doi: str = ""
    github_url: str = ""
    docs_url: str = ""

    hyperparam_scan: bool = False

    optimizer: str = "pymoo"  # "optuna" or "pymoo"

    # Optuna-specific knobs
    study_name: str = ""
    sampler: str = "TPESampler"
    pruner: str = "MedianPruner"
    n_trials: int = 0

    # Data scaling & weighting
    scaling_method: str = "none"
    weighting_method_protein: str = "uniform"
    weighting_method_rna: str = "uniform"
    weighting_method_phospho: str = "uniform"

    # Sensitivity analysis
    sensitivity_analysis: bool = False
    sensitivity_perturbation: float = 0.2
    sensitivity_trajectories: int = 1000
    sensitivity_levels: int = 400
    sensitvity_top_curves: int = 50
    sensitivity_metric: str = "total_signal"

    # Models metadata
    available_models: tuple[str, ...] = ()


def load_config_toml(path: str | Path) -> PhosKinConfig:
    """Read the `[networkmodel]` section of a TOML file into a `PhosKinConfig`.

    Missing keys take built-in defaults. Some settings accept alternative key names (for example `output_dir` or
    `output_directory`, `lambda_prior` or `regularization.lambda`). Missing phospho data falls back to the `ms`
    file and missing phospho time points to the protein time points.

    Args:
        path: Path to the TOML file.

    Returns:
        The parsed settings.

    Raises:
        ValueError: An entry in `bounds` is not a two-element list `[min, max]`.
    """
    path = Path(path)

    with path.open("rb") as f:
        full_cfg = tomllib.load(f)

    cfg = (full_cfg or {}).get("networkmodel", {}) or {}

    # -------------------------
    # 0) Metadata
    # -------------------------
    app_name = cfg.get("app_name", "Phoskintime-Global")
    version = cfg.get("version", "0.1.0")
    parent_package = cfg.get("parent_package", "phoskintime")
    citation = cfg.get("citation", "")
    doi = cfg.get("doi", "")
    github_url = cfg.get("github_url", "")
    docs_url = cfg.get("docs_url", "")

    # -------------------------
    # 1) Inputs
    # -------------------------
    kinase_net = cfg.get("kinase_net", "data/input2.csv")
    tf_net = cfg.get("tf_net", "data/input4.csv")
    ms_data = cfg.get("ms", "data/input1.csv")
    rna_data = cfg.get("rna", "data/input3.csv")

    phospho_data = cfg.get("phospho", None)
    if not phospho_data:
        phospho_data = cfg.get("ms", "data/input1.csv")

    kinopt_res = cfg.get("kinopt", "data/kinopt_results.xlsx")
    tfopt_res = cfg.get("tfopt", "data/tfopt_results.xlsx")

    # -------------------------
    # 2) Output & Run Settings
    # -------------------------
    res_dir = cfg.get("output_dir", cfg.get("output_directory", "results_global"))
    cores = int(cfg.get("cores", 0))
    seed = int(cfg.get("seed", 42))
    refine = bool(cfg.get("refine", False))
    num_refine = int(cfg.get("num_refinements", cfg.get("num_refine", 0)))

    # -------------------------
    # 3) Data inference flags
    # -------------------------
    normalize_fc_steady = bool(cfg.get("normalize_fc_steady", False))
    use_initial_condition_from_data = bool(cfg.get("use_initial_condition_from_data", True))

    # -------------------------
    # 4) Timepoints
    # -------------------------
    tp_cfg = cfg.get("timepoints", {}) or {}
    tp_prot = tp_cfg.get("protein", []) or []
    tp_rna = tp_cfg.get("rna", []) or []
    tp_phospho = tp_cfg.get("phospho_protein", None)

    # If phospho timepoints are missing, fall back to protein timepoints (sane default)
    if not tp_phospho:
        tp_phospho = tp_prot

    time_points_prot = np.asarray(tp_prot, dtype=float)
    time_points_rna = np.asarray(tp_rna, dtype=float)
    time_points_phospho = np.asarray(tp_phospho, dtype=float)

    # -------------------------
    # 5) Model(s)
    # -------------------------
    models_cfg = cfg.get("models", {}) or {}
    model = models_cfg.get("default_model", cfg.get("model", "combinatorial"))
    available_models = tuple(models_cfg.get("available_models", []) or [])

    # -------------------------
    # 6) Optimizer selection + params
    # -------------------------
    optimizer = str(cfg.get("optimizer", "pymoo")).strip().lower()

    hyp_scan = bool(cfg.get("hyperparam_scan", False))

    # Pymoo-style knobs
    max_iter = int(cfg.get("n_gen", 200))
    pop_size = int(cfg.get("pop", 100))

    # Loss
    loss_mode = int(cfg.get("loss", 0))

    # Optuna knobs
    study_name = str(cfg.get("study_name", ""))
    sampler = str(cfg.get("sampler", "TPESampler"))
    pruner = str(cfg.get("pruner", "MedianPruner"))
    n_trials = int(cfg.get("n_trials", 0))

    # -------------------------
    # 7) Regularization (loss weights)
    # -------------------------
    # Support both the new flat keys and any legacy nested dicts if they exist.
    reg_cfg = cfg.get("regularization", {}) or {}
    reg_lambda = float(cfg.get("lambda_prior", reg_cfg.get("lambda", 0.01)))
    reg_protein = float(cfg.get("lambda_protein", reg_cfg.get("protein", 1.0)))
    reg_rna = float(cfg.get("lambda_rna", reg_cfg.get("rna", 1.0)))
    reg_phospho = float(cfg.get("lambda_phospho", reg_cfg.get("phospho", 1.0)))

    # -------------------------
    # 8) Solver
    # -------------------------
    sol_cfg = cfg.get("solver", {}) or {}
    use_custom_solver = bool(sol_cfg.get("use_custom_solver", False))
    ode_abs_tol = float(sol_cfg.get("absolute_tolerance", 1e-8))
    ode_rel_tol = float(sol_cfg.get("relative_tolerance", 1e-8))
    ode_max_steps = int(sol_cfg.get("max_timesteps", 200000))

    # -------------------------
    # 9) Bounds
    # -------------------------
    b = cfg.get("bounds", {}) or {}
    bounds_config: dict[str, tuple[float, float]] = {}
    for k, v in b.items():
        if not (isinstance(v, list) and len(v) == 2):
            raise ValueError(f"bounds.{k} must be a 2-element array [min, max], got: {v}")
        bounds_config[k] = (float(v[0]), float(v[1]))

    # -------------------------
    # 10) Scaling & weighting
    # -------------------------
    scaling_method = str(cfg.get("scaling_method", "none"))
    weighting_method_protein = str(cfg.get("weighting_method_protein", "uniform"))
    weighting_method_rna = str(cfg.get("weighting_method_rna", "uniform"))
    weighting_method_phospho = str(cfg.get("weighting_method_phospho", "uniform"))

    # -------------------------
    # 11) Sensitivity analysis
    # -------------------------
    sensitivity_analysis = bool(cfg.get("sensitivity_analysis", False))
    sensitivity_perturbation = float(cfg.get("sensitivity_perturbation", 0.2))
    sensitivity_trajectories = int(cfg.get("sensitivity_trajectories", 1000))
    sensitivity_levels = int(cfg.get("sensitivity_levels", 400))
    sensitivity_top_curves = int(cfg.get("sensitivity_top_curves", 50))  # key matches TOML
    sensitivity_metric = str(cfg.get("sensitivity_metric", "total_signal"))

    return PhosKinConfig(
        kinase_net=kinase_net,
        tf_net=tf_net,

        ms_data=ms_data,
        rna_data=rna_data,
        phospho_data=phospho_data,

        kinopt_results=kinopt_res,
        tfopt_results=tfopt_res,

        normalize_fc_steady=normalize_fc_steady,
        use_initial_condition_from_data=use_initial_condition_from_data,

        time_points_prot=time_points_prot,
        time_points_rna=time_points_rna,
        time_points_phospho=time_points_phospho,

        bounds_config=bounds_config,

        model=model,

        use_custom_solver=use_custom_solver,
        ode_abs_tol=ode_abs_tol,
        ode_rel_tol=ode_rel_tol,
        ode_max_steps=ode_max_steps,

        loss_mode=loss_mode,
        maximum_iterations=max_iter,
        population_size=pop_size,

        seed=seed,
        cores=cores,

        refine=refine,
        num_refine=num_refine,

        regularization_rna=reg_rna,
        regularization_lambda=reg_lambda,
        regularization_phospho=reg_phospho,
        regularization_protein=reg_protein,

        results_dir=res_dir,

        app_name=app_name,
        version=version,
        parent_package=parent_package,
        citation=citation,
        doi=doi,
        github_url=github_url,
        docs_url=docs_url,

        hyperparam_scan=hyp_scan,

        optimizer=optimizer,
        study_name=study_name,
        sampler=sampler,
        pruner=pruner,
        n_trials=n_trials,

        scaling_method=scaling_method,

        weighting_method_protein=weighting_method_protein,
        weighting_method_rna=weighting_method_rna,
        weighting_method_phospho=weighting_method_phospho,

        sensitivity_analysis=sensitivity_analysis,
        sensitivity_perturbation=sensitivity_perturbation,
        sensitivity_trajectories=sensitivity_trajectories,
        sensitivity_levels=sensitivity_levels,
        sensitvity_top_curves=sensitivity_top_curves,
        sensitivity_metric=sensitivity_metric,

        available_models=available_models,
    )
