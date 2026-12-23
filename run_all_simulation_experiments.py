"""Simulated clusters with known areas in 2, 5, 10 and 20 dimensions.

usage: python run_all_simulation_experiments.py [dimensions] [simulations]
"""

import json
import os
import sys

import numpy as np

from cartogram import cartogram, mean_log_radius
from datasets import CACHE, RESULTS
from dtsne import dtsne
from mapping_methods import METHODS, compute_map
from measures import disc_area, ellipse_area


def clusters(seed, dimension=20, groups=12, space=20):
    """Gaussian clusters whose numbers of points and spreads vary independently on a logarithmic scale."""
    g = np.random.default_rng(1000 + seed)
    n = np.round(np.exp(g.uniform(np.log(60), np.log(400), groups))).astype(int)
    spread, centers = 2 ** g.uniform(-2, 2, groups), []
    for c in range(groups):
        f = 1.0
        while True:
            p = g.normal(size=space)
            p *= f * 40 * g.uniform(0.3, 1) / np.linalg.norm(p) * 2
            f *= 1.02
            apart = [np.linalg.norm(p - q) > 2.2 * np.sqrt(space) * (spread[c] + s) for q, s in zip(centers, spread)]
            if all(apart):
                centers.append(p)
                break
    if dimension == space:
        x = [centers[c] + spread[c] * g.normal(size=(n[c], space)) for c in range(groups)]
        return np.concatenate(x), np.repeat(np.arange(groups), n), n, spread
    x = []
    for c in range(groups):
        points = g.normal(size=(n[c], dimension))
        x.append(centers[c] + spread[c] * points @ np.linalg.qr(g.normal(size=(space, dimension)))[0].T)
    x = np.concatenate(x)
    return x + 1e-6 * g.normal(size=x.shape), np.repeat(np.arange(groups), n), n, spread


def maps(x, seed, dimension):
    methods = METHODS if dimension == 20 else ["t-SNE", "den-SNE", "densMAP", "dtSNE"]
    path = f"{CACHE}/clusters-{dimension}-{seed}.npz"
    z = dict(np.load(path)) if os.path.exists(path) else {}
    for method in methods:
        if method not in z:
            z[method] = np.asarray(compute_map(method, x, seed), float)
    np.savez(path, **z)
    z["dtSNE, perplexity 30"] = dtsne(x, seed, perplexity=30.0)
    z["Cartogram"] = cartogram(x, z["t-SNE"], mean_log_radius(x))
    return z


if __name__ == "__main__":
    dimensions = [int(v) for v in sys.argv[1].split(",")] if len(sys.argv) > 1 else (20, 10, 5, 2)
    seeds = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else range(10)
    rows = []
    for dimension in dimensions:
        for seed in seeds:
            x, labels, n, spread = clusters(seed, dimension)
            for method, y in maps(x, seed, dimension).items():
                areas = zip(ellipse_area(y, labels), disc_area(y, labels))
                rows += [
                    dict(
                        dimension=dimension,
                        simulation=seed,
                        method=method,
                        cluster=c,
                        n=int(n[c]),
                        spread=float(spread[c]),
                        ellipse=float(e),
                        discs=float(d),
                    )
                    for c, (e, d) in enumerate(areas)
                ]
            json.dump(rows, open(f"{RESULTS}/simulations.json", "w"))
            print(dimension, seed, flush=True)
