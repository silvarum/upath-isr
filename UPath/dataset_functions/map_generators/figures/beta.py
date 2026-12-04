import numpy as np

def generate_beta(len_side=64) -> np.ndarray:
    beta = np.ones((len_side, len_side), dtype=bool)
    k = np.random.beta(2, 2)
    mask = np.random.random(size=(len_side, len_side)) < k
    beta[mask] = 0
    return beta
