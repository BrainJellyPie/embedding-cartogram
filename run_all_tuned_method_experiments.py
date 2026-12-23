"""Density-aware methods with different parameter values, one sample of each test data set.

usage: python run_all_tuned_method_experiments.py [methods] [data sets]
"""

import json
import sys

import numpy as np

from datasets import RESULTS, TEST
from mapping_methods import compute_map, load_maps
from measures import Evaluation

PUBLISHED = {"den-SNE": 0.1, "densMAP": 2.0, "ScaleMAP": 1.0, "DR-SNE": 0.01, "dtSNE": 100.0}
COMMON = [1 / 16, 1 / 4, 1 / 2, 1, 2, 4, 16]
FACTORS = {
    "den-SNE": COMMON,
    "ScaleMAP": COMMON,
    "densMAP": [1 / 256, 1 / 64] + COMMON,
    "DR-SNE": [1 / 256, 1 / 64] + COMMON,
    "dtSNE": [0.15, 0.3, 1, 2],
}

if __name__ == "__main__":
    methods = sys.argv[1].split(",") if len(sys.argv) > 1 else list(PUBLISHED)
    rows = []
    for name in sys.argv[2].split(",") if len(sys.argv) > 2 else TEST:
        z = load_maps(name, 0, methods)
        evaluation = Evaluation(z["X"], z["y"])
        for method in methods:
            for factor in FACTORS[method]:
                value = factor * PUBLISHED[method]
                y = np.asarray(z[method] if factor == 1 else compute_map(method, z["X"], 0, value), float)
                if np.isfinite(y).all():
                    rows.append(dict(data=name, method=method, factor=factor, value=value, **evaluation.score(y)))
        json.dump(rows, open(f"{RESULTS}/tuned_methods.json", "w"))
        print(name, flush=True)
