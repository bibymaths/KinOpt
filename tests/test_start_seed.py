"""The starting values are drawn from a seed set in config.toml ([kinopt] start_seed)."""
import numpy as np

from config_loader import load
from kinopt.local.config.constants import START_SEED
from kinopt.local.optcon import init_parameters


def test_start_seed_comes_from_config():
    assert isinstance(START_SEED, int)
    assert START_SEED == load("local", "kinopt")["start_seed"]


def test_same_seed_gives_same_starting_values():
    a, bounds_a = init_parameters(5, -4.0, 4.0, [2, 1, 3], seed=START_SEED)
    b, bounds_b = init_parameters(5, -4.0, 4.0, [2, 1, 3], seed=START_SEED)
    c, _ = init_parameters(5, -4.0, 4.0, [2, 1, 3], seed=START_SEED + 1)
    np.testing.assert_array_equal(a, b)
    assert bounds_a == bounds_b
    assert not np.array_equal(a, c)
    assert np.all((a[:5] >= 0) & (a[:5] <= 1)) and np.all((a[5:] >= -4) & (a[5:] <= 4))
