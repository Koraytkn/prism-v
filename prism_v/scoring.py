import numpy as np
from scipy.stats import rankdata


def auroc(a0: np.ndarray, a1: np.ndarray) -> float:
    """AUROC of target activations a1 vs control activations a0; ties count one half."""
    n, m = len(a0), len(a1)
    ranks = rankdata(np.concatenate([a0, a1]), method="average")
    return float((ranks[n:].sum() - m * (m + 1) / 2.0) / (n * m))


def mad(a0: np.ndarray, a1: np.ndarray) -> float:
    """Mean activation difference in units of the control standard deviation (ddof=1)."""
    return (float(a1.mean()) - float(a0.mean())) / float(a0.std(ddof=1))
