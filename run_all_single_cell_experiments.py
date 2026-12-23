"""Correction of four public UMAP maps, local areas of cell populations and processing of the counts.

usage: python run_all_single_cell_experiments.py [data sets]
"""

import json
import sys

import h5py
import numpy as np
from scipy.stats import spearmanr

from cartogram import cartogram, mean_log_radius
from datasets import DATA, RESULTS, cells, principal_components, raw_counts
from measures import Evaluation, log2_area

SMALL = (5, 10, 20)


def public_components(name, computed):
    """Principal components stored with the public map, where the file contains them."""
    with h5py.File(f"{DATA}/{name}.h5ad", "r") as h:
        stored = isinstance(h["obsm"], h5py.Group) and "X_pca" in h["obsm"]
        return np.asarray(h["obsm/X_pca"][()], float) if stored else computed


def equal_depth(counts, depth, rng):
    """Random reduction of the counts of every cell to the same depth. Cells with fewer counts are left out."""
    out, keep = counts.copy(), np.zeros(counts.shape[0], bool)
    for i in range(counts.shape[0]):
        a, b = counts.indptr[i], counts.indptr[i + 1]
        c = np.round(counts.data[a:b]).astype(int)
        if c.sum() >= depth:
            out.data[a:b] = rng.multivariate_hypergeometric(c, depth)
            keep[i] = True
    return out[keep], keep


def populations(name, x, labels, names, umap, corrected, rng):
    counts, size = raw_counts(name), np.bincount(labels)
    members = np.where(size > 25)[0]

    def relative(values, y=labels):
        return {
            names[c]: float(2 ** (np.median(values[y == c]) - np.median(values))) for c in members if (y == c).sum() > 15
        }

    def ratios(embedding, k):
        a, b = log2_area(x, k), log2_area(embedding, k)
        shift = np.median(b - a)
        return {names[c]: float(2 ** (np.median(b[labels == c]) - np.median(a[labels == c]) - shift)) for c in members}

    components = principal_components(counts)
    areas = {"30 neighbors": relative(log2_area(x))}
    areas.update({f"{k} neighbors": relative(log2_area(x, k)) for k in (10, 15, 50)})
    areas["50 components"] = relative(log2_area(components))
    areas.update({f"{p} components": relative(log2_area(components[:, :p])) for p in (10, 20, 30)})
    areas.update({f"{g} genes": relative(log2_area(principal_components(counts, g))) for g in (1000, 5000)})
    depth = int(np.quantile(np.asarray(counts.sum(1)).ravel(), 0.1))
    reduced, keep = equal_depth(counts, depth, rng)
    reduced = principal_components(reduced)
    areas["equal depth"] = relative(log2_area(reduced), labels[keep])
    areas["equal depth, 20 components"] = relative(log2_area(reduced[:, :20]), labels[keep])
    fine = cartogram(x, umap, mean_log_radius(x, SMALL), neighborhoods=SMALL)
    maps = {"original": umap, "cartogram": corrected, "cartogram, 5, 10 and 20 neighbors": fine}
    return dict(
        cells={names[c]: int(size[c]) for c in members},
        data_areas=areas,
        map_areas={m: relative(log2_area(y)) for m, y in maps.items()},
        ratios={f"{m}, k={k}": ratios(y, k) for m, y in maps.items() for k in (8, 30)},
        equal_depth=corrected_at_equal_depth(reduced, labels[keep], umap[keep], depth),
    )


def corrected_at_equal_depth(x, labels, umap, depth):
    size = np.bincount(labels)
    members = np.where(size > 25)[0]
    evaluation, corrected, data = Evaluation(x, labels), cartogram(x, umap, mean_log_radius(x)), log2_area(x)

    def median(values):
        return np.array([np.median(values[labels == c]) for c in members])

    def summary(embedding):
        area = log2_area(embedding)
        ratio = 2 ** (median(area) - median(data) - np.median(area - data))
        return dict(
            rank_correlation=float(spearmanr(median(data), median(area))[0]),
            matching=int(((ratio > 0.8) & (ratio < 1.25)).sum()),
            **evaluation.score(embedding),
        )

    return dict(cells=len(x), depth=depth, populations=len(members), original=summary(umap), cartogram=summary(corrected))


if __name__ == "__main__":
    out, rng = {}, np.random.default_rng(0)
    for name in sys.argv[1].split(",") if len(sys.argv) > 1 else ("dentate", "pancreas", "pbmc3k", "kang"):
        computed, labels, names, umap = cells(name)
        x = public_components(name, computed)
        corrected, evaluation = cartogram(x, umap, mean_log_radius(x)), Evaluation(x, labels)
        out[name] = dict(original=evaluation.score(umap), cartogram=evaluation.score(corrected))
        if name != "kang":  # the interferon data have treatment groups instead of cell populations
            out[name]["populations"] = populations(name, x, labels, names, umap, corrected, rng)
        json.dump(out, open(f"{RESULTS}/single_cell.json", "w"))
        print(name, flush=True)
