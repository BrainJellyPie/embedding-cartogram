"""Comparison of 11 mapping methods, their cartograms and five alternative corrections on 24 data sets.

usage: python run_all_benchmark_experiments.py [data sets] [samples]
"""

import json
import sys

import numpy as np

from alternative_corrections import CORRECTIONS
from cartogram import cartogram, deformation, mean_log_radius
from datasets import RESULTS, TEST, TUNING
from mapping_methods import METHODS, load_maps
from measures import Evaluation, displacement, flipped_triangles, log2_area, nearest_neighbors, neighbor_retention


def regular_grid(points, m=65):
    low, high = points.min(0), points.max(0)
    margin = 0.15 * (high - low).max()
    axes = [np.linspace(low[i] - margin, high[i] + margin, m) for i in (0, 1)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 2)


def variation(data_area, embedding):
    """Variation of the data area among the 15 nearest map neighbors."""
    v = data_area - data_area[nearest_neighbors(embedding, 15)[1]].mean(1)
    return float(2 ** np.median(np.abs(v - np.median(v))))


def compare(name, sample):
    z = load_maps(name, sample)
    x, rows = z["X"], []
    evaluation, radius = Evaluation(x, z["y"]), mean_log_radius(x)
    group = "tuning" if name in TUNING else "test"

    def add(kind, method, embedding, **more):
        rows.append(
            dict(data=name, group=group, sample=sample, kind=kind, method=method, **evaluation.score(embedding), **more)
        )

    for method in METHODS:
        y = z[method].astype(float)
        add("original", method, y, seconds=float(z["time " + method]), variation=variation(log2_area(x), y))
        corrected = cartogram(x, y, radius)
        determinant, ratio = deformation(x, y, radius, at=np.r_[y, regular_grid(y)])
        predicted = float(np.mean(4 / np.pi * np.arctan(ratio[: len(y)] ** -0.5)))
        add(
            "cartogram",
            method,
            corrected,
            retention=neighbor_retention(y, corrected),
            predicted_retention=predicted,
            positive_determinants=float((determinant > 0).mean()),
            flipped=flipped_triangles(y, corrected),
            displacement=displacement(y, corrected),
        )
    y = z["t-SNE"].astype(float)
    for correction, function in CORRECTIONS.items():
        corrected = function(x, y, radius)
        add(
            correction,
            "t-SNE",
            corrected,
            retention=neighbor_retention(y, corrected),
            flipped=flipped_triangles(y, corrected),
        )
    return rows


if __name__ == "__main__":
    names = sys.argv[1].split(",") if len(sys.argv) > 1 else TEST + TUNING
    samples = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else range(5)
    results = []
    for sample in samples:
        for name in names:
            results += compare(name, sample)
            json.dump(results, open(f"{RESULTS}/benchmark.json", "w"))
            print(name, sample, flush=True)
