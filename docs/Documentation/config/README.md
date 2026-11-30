# Runtime Configuration Utilities

The `config` package contains small runtime helpers that are importable in this repository.

---

## Package Structure

```text
config/
├── __init__.py
├── cli.py
└── logconf.py
```

---

## `config.cli`

`config.cli` is a Typer wrapper with two commands, run as `python -m config.cli <command>`:

- `kinopt`: runs `python -m kinopt.local` and passes every further option through, e.g.
  `python -m config.cli kinopt --method scipy-slsqp`.
- `clean`: deletes caches and build artifacts (`__pycache__`, `build`, `dist`, `*.egg-info`, …) in the
  repository, without entering `.git`, `.pixi` or virtual environments.

---

## `config.logconf`

`config.logconf` sets up console and optional file logging. Use `setup_logger()` from this module when runtime code
needs consistent logging behavior.

---

## `config_loader.py`

The root-level `config_loader.py` module loads `config.toml`, caches parsed configuration data, and applies
mode-specific overrides for configuration sections.
