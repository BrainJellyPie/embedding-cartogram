"""One class of a real data set is scaled about its mean by a known factor.

usage: python run_all_scaled_class_experiments.py [data sets]
"""

import json
import os
import sys

import numpy as np

from cartogram import cartogram, mean_log_radius
from datasets import CACHE, RESULTS, load
from mapping_methods import compute_map
from measures import disc_area, ellipse_area

CLASSES = {"fashion": 1, "optdigits": 0, "pbmc3k": 2, "levine13": None}  # None: the largest class
FACTORS = [2.0**q for q in (-2, -1.5, -1, -0.5, 0, 0.5, 1)]
METHODS = ["t-SNE", "UMAP", "PaCMAP", "den-SNE", "densMAP", "ScaleMAP", "DR-SNE", "dtSNE"]

if __name__ == "__main__":
    rows = []
    for name in sys.argv[1].split(",") if len(sys.argv) > 1 else CLASSES:
        data, labels = load(name, 0)
        target = np.argsort(-np.bincount(labels))[0] if CLASSES[name] is None else CLASSES[name]
        inside = labels == target
        for i, factor in enumerate(FACTORS):
            x = data.copy()
            mean = x[inside].mean(0)
            x[inside] = mean + factor * (x[inside] - mean)
            path = f"{CACHE}/scaled-{name}-{i}.npz"
            z = dict(np.load(path)) if os.path.exists(path) else {}
            for method in METHODS:
                if method not in z:
                    z[method] = np.asarray(compute_map(method, x, 0), float)
            np.savez(path, **z)
            z["Cartogram"] = cartogram(x, z["t-SNE"], mean_log_radius(x))
            for method, y in z.items():
                rows.append(
                    dict(
                        data=name,
                        factor=factor,
                        method=method,
                        target=int(target),
                        n=np.bincount(labels).tolist(),
                        ellipse=ellipse_area(y, labels).tolist(),
                        discs=disc_area(y, labels).tolist(),
                    )
                )
            json.dump(rows, open(f"{RESULTS}/scaled_classes.json", "w"))
            print(name, factor, flush=True)
