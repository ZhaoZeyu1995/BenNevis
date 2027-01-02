"""
Random seed setting

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2024
"""

import random

import numpy as np
import torch


#: The seed every training used before it could be chosen.
DEFAULT_SEED = 1368


def sampler_seed(seed: int) -> int:
    """
    The seed to give the training sampler, for a training seed.

    The samplers reseed themselves each epoch from a seed of their own, which
    `setup_seed` does not reach. It has always been 0, and `DEFAULT_SEED`
    keeps that so existing results stay comparable. Any other seed is used as
    it is.

    Arguments
    ---------
    seed : int
        The training seed.

    Returns
    -------
    int
        The seed to give the sampler.
    """
    return 0 if seed == DEFAULT_SEED else seed


def setup_seed(seed: int = DEFAULT_SEED):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # For multi-GPU setups
    np.random.seed(seed)
    random.seed(seed)
