"""Computing time and area error for up to 70,000 clothing images, and local areas of the classes.

usage: python run_all_scaling_experiments.py [numbers of images]
"""

import json
import os
import sys
import time

import numpy as np
import openTSNE
from sklearn.decomposition import PCA

from cartogram import cartogram, mean_log_radius
from datasets import CACHE, RESULTS, fashion_images
from mapping_methods import compute_map
from measures import log2_area, log_radius, nearest_neighbors

CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]


def images():
    path = f"{CACHE}/clothing.npz"
    if not os.path.exists(path):
        (a, u), (b, v) = fashion_images("train"), fashion_images("t10k")
        x = PCA(50, random_state=0).fit_transform(np.concatenate([a, b])).astype(np.float32)
        np.savez(path, X=x, y=np.concatenate([u, v]))
    z = np.load(path)
    return z["X"].astype(float), z["y"]


def timed_map(method, x):
    start = time.time()
    if method == "t-SNE":
        y = openTSNE.TSNE(n_jobs=1, random_state=0, negative_gradient_method="fft").fit(x)
    else:
        y = compute_map(method, x, 0)
    return np.asarray(y, float), time.time() - start


def area_error(distances, embedding, k=30):
    deviation = 2 * (log_radius(nearest_neighbors(embedding, k)[0], k) - log_radius(distances, k)) / np.log(2)
    return float(2 ** np.median(np.abs(deviation - np.median(deviation))))


def class_areas(points, labels):
    a = log2_area(points)
    return {c: float(2 ** (np.median(a[labels == i]) - np.median(a))) for i, c in enumerate(CLASSES)}


if __name__ == "__main__":
    data, labels = images()
    order, rows = np.random.default_rng(0).permutation(len(data)), []
    for method in ("UMAP", "densMAP", "PaCMAP"):  # compile before the first measurement
        compute_map(method, data[order[:5000]], 0)
    for n in [int(v) for v in sys.argv[1].split(",")] if len(sys.argv) > 1 else (1000, 2000, 5000, 10000, 20000, 70000):
        x, y = data[order[:n]], labels[order[:n]]
        start = time.time()
        distances = nearest_neighbors(x, 50)[0]
        search = time.time() - start
        radius = mean_log_radius(None, distances=distances)
        for method in ["UMAP", "PaCMAP", "t-SNE", "densMAP"] + (["den-SNE"] if n <= 20000 else []):
            embedding, seconds = timed_map(method, x)
            rows.append(dict(n=n, map=method, seconds=seconds, area_error=area_error(distances, embedding)))
            if method in ("UMAP", "t-SNE"):
                start = time.time()
                corrected = cartogram(x, embedding, radius)
                seconds = search + time.time() - start
                rows.append(
                    dict(
                        n=n,
                        map=f"cartogram of the {method} map",
                        seconds=seconds,
                        area_error=area_error(distances, corrected),
                    )
                )
                if n == len(data) and method == "t-SNE":
                    for title, points in (("data", x), ("t-SNE", embedding), ("cartogram", corrected)):
                        rows.append(dict(n=n, map=title, class_areas=class_areas(points, y)))
            json.dump(rows, open(f"{RESULTS}/scaling.json", "w"))
        print(n, flush=True)
