"""KinOpt run bundles: one self-contained folder (or zip) per run, the single input of kinopt-vis.

``make_bundle(results_dir)`` writes ``<run>.kinopt/`` (and optionally ``<run>.kinopt.zip``) from a results folder;
``check_bundle(path)`` validates a bundle against the contract (``contracts/kinopt/1.0``) and its manifest hashes.
The command line is ``kinopt bundle <results_dir>`` and ``kinopt bundle --check <bundle>``.
"""
from kinopt.bundle.build import DEFAULT_MAX_INPUT_BYTES, KINOPT_DOI, build_tables, make_bundle
from kinopt.bundle.contract import (BUNDLE_SCHEMA, CONTRACT_DIR, BundleCheck, check_bundle, load_contract,
                                    validate_manifest)

__all__ = ["BUNDLE_SCHEMA", "CONTRACT_DIR", "DEFAULT_MAX_INPUT_BYTES", "KINOPT_DOI", "BundleCheck", "build_tables",
           "check_bundle", "load_contract", "make_bundle", "validate_manifest"]
