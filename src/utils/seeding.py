"""
[Input: seed (int)]
        │
        ▼
[random.seed, np.random.seed, torch.manual_seed]
        │
        ▼
[Output: None — process-global RNG state is seeded]
"""

import random

import numpy as np
import torch


def set_global_seed(seed):
    """Seed every RNG this project's CLI scripts touch before data loading
    or model construction, so a full pipeline run is reproducible end to
    end (ADR: "a fixed random seed applied everywhere randomness occurs").

    Args:
        seed (int): Random seed shared by `random`, `numpy`, and `torch`.

    Returns:
        None.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
