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

`config.cli` is a Typer wrapper (`kinopt`, `clean`, `all` commands) around the module entry points. Use
`python -m kinopt.local` (or `pixi run kinopt-local`) directly: the wrapper still offers an `evol` mode, whose module
was removed, and, when a config file is given, passes a `--conf` option that `kinopt.local` does not accept.

---

## `config.logconf`

`config.logconf` sets up console and optional file logging. Use `setup_logger()` from this module when runtime code
needs consistent logging behavior.

---

## `config_loader.py`

The root-level `config_loader.py` module loads `config.toml`, caches parsed configuration data, and applies
mode-specific overrides for configuration sections.
