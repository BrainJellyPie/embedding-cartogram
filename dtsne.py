"""dtSNE (Fischer, Burkholz & Vreeken, arXiv 2301.13732), implemented from the published equations.

Distances on the map are divided by the local distance scales of the data.
"""

import ctypes
import os

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances

ROOT = os.path.dirname(os.path.abspath(__file__))


def bandwidths(squared, perplexity, steps=60):
    """Standard deviation of the Gaussian around every point that gives the requested perplexity."""
    n = len(squared)
    low, high = np.full(n, -60.0), np.full(n, 60.0)
    squared = squared + np.diag(np.full(n, np.inf))
    nearest, target = squared.min(1, keepdims=True), np.log(perplexity)
    for _ in range(steps):
        b = (low + high) / 2
        weights = np.exp(-(squared - nearest) * np.exp(b)[:, None])
        total = weights.sum(1)
        energy = np.where(np.isfinite(squared), squared - nearest, 0) * weights
        above = np.log(total) + np.exp(b) * energy.sum(1) / total > target
        low, high = np.where(above, b, low), np.where(above, high, b)
    return np.sqrt(0.5 * np.exp(-b))


def dtsne(x, seed=0, perplexity=100.0, iterations=1000, early=250, exaggeration=12.0):
    n = len(x)
    squared = pairwise_distances(x, metric="sqeuclidean")
    s = bandwidths(squared, min(perplexity, (n - 1) / 3))
    pair = (s[:, None] + s[None]) / 2
    scaling = np.ascontiguousarray((pair.min() / pair) ** 2, np.float32)
    logits = -squared / (2 * pair**2)
    np.fill_diagonal(logits, -np.inf)
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    p = np.ascontiguousarray((p + p.T) / (2 * n), np.float32)
    y = PCA(2, random_state=seed).fit_transform(x)
    y = np.ascontiguousarray(1e-4 * y / y[:, 0].std(), np.float64)
    core = ctypes.CDLL(os.path.join(ROOT, "dtsne_core.so")).dtsne
    core.restype = ctypes.c_double
    pointers = [a.ctypes.data_as(ctypes.c_void_p) for a in (p, scaling, y)]
    core(n, *pointers, iterations, early, ctypes.c_float(exaggeration), ctypes.c_float(n / 12))
    return y
