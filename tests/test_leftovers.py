"""PhosKinTime leftovers are gone: the logger is called "kinopt"; config_loader has no PhosKinTime classes."""
import logging

import config_loader
from config import logconf as config_logconf
from kinopt.local.config import logconf as kinopt_logconf


def test_logger_is_named_kinopt(tmp_path):
    assert kinopt_logconf.DEFAULT_LOGGER_NAME == "kinopt"
    assert config_logconf.DEFAULT_LOGGER_NAME == "kinopt"
    lazy = kinopt_logconf.LazyLogger(log_dir=tmp_path)
    assert lazy.name == "kinopt"
    assert isinstance(logging.getLogger("kinopt"), logging.Logger)


def test_config_loader_has_no_phoskintime_classes():
    for name in ("PhosKinConfig", "load_config_toml"):
        assert not hasattr(config_loader, name), name
