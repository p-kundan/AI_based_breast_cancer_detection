import random

import numpy as np
import torch

from src.utils.seeding import set_global_seed


def test_same_seed_reproduces_identical_random_draws_across_libraries():
    set_global_seed(42)
    first = (random.random(), np.random.rand(), torch.rand(1).item())

    set_global_seed(42)
    second = (random.random(), np.random.rand(), torch.rand(1).item())

    assert first == second


def test_different_seeds_produce_different_draws():
    set_global_seed(1)
    first = torch.rand(1).item()

    set_global_seed(2)
    second = torch.rand(1).item()

    assert first != second
