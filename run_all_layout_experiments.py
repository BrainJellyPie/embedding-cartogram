"""Displacement between maps of the same data after alignment.

usage: python run_all_layout_experiments.py [data sets] [samples]
"""

import json
import sys

import numpy as np
import umap
from sklearn.manifold import TSNE

from cartogram import cartogram, mean_log_radius
from datasets import RESULTS, TEST
from mapping_methods import load_maps
from measures import displacement

PAIRS = [("t-SNE", "den-SNE"), ("t-SNE", "DR-SNE"), ("t-SNE", "dtSNE"), ("UMAP", "densMAP"), ("UMAP", "ScaleMAP")]


def independent_maps(x, start):
    yield "t-SNE", "t-SNE, perplexity 50", TSNE(random_state=1, init="pca", perplexity=50).fit_transform(x)
    yield "UMAP", "UMAP, independent map", umap.UMAP(random_state=1).fit_transform(x)
    centered = start - start.mean(0)
    initial = (10 * centered / np.abs(centered).max()).astype(np.float32)
    densmap = umap.UMAP(densmap=True, random_state=0, init=initial).fit_transform(x)
    yield "UMAP", "densMAP, started from the UMAP map", densmap


if __name__ == "__main__":
    names = sys.argv[1].split(",") if len(sys.argv) > 1 else TEST
    samples = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else range(5)
    rows = []
    for sample in samples:
        for name in names:
            z = load_maps(name, sample)
            x = z["X"]
            radius = mean_log_radius(x)

            def add(reference, second, y):
                value = displacement(z[reference].astype(float), np.asarray(y, float))
                rows.append(dict(data=name, sample=sample, reference=reference, second=second, displacement=value))

            for reference, second in PAIRS:
                add(reference, second, z[second])
            for reference in ("t-SNE", "UMAP"):
                add(reference, "Cartogram", cartogram(x, z[reference].astype(float), radius))
            if sample == 0:
                for reference, second, y in independent_maps(x, z["UMAP"].astype(float)):
                    add(reference, second, y)
            json.dump(rows, open(f"{RESULTS}/layout.json", "w"))
            print(name, sample, flush=True)
