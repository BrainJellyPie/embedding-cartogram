"""The 11 mapping methods of the comparison with their published parameter values.

usage: python mapping_methods.py [data sets] [samples]
"""

import ast
import ctypes
import os
import sys
import time
import warnings

import numpy as np

from datasets import CACHE, ROOT, TEST, TUNING, load

warnings.filterwarnings("ignore")
METHODS = ["t-SNE", "UMAP", "PaCMAP", "LocalMAP", "TriMap", "PHATE", "den-SNE", "densMAP", "ScaleMAP", "DR-SNE", "dtSNE"]
THIRD_PARTY = os.environ.get("CARTOGRAM_THIRD_PARTY", os.path.join(ROOT, "third_party"))


def compute_map(method, x, seed, parameter=None):
    """Two-dimensional map of x. `parameter` replaces the density weight, the scale weight or the perplexity."""
    if method == "t-SNE":
        from sklearn.manifold import TSNE

        return TSNE(random_state=seed, init="pca").fit_transform(x)
    if method in ("UMAP", "densMAP"):
        import umap

        options = {} if parameter is None else dict(dens_lambda=parameter)
        return umap.UMAP(densmap=method == "densMAP", random_state=seed, **options).fit_transform(x)
    if method == "ScaleMAP":
        import scaleMAP

        weight = 1.0 if parameter is None else parameter
        return scaleMAP.UMAP(scalemap=True, scale_lambda=weight, random_state=seed).fit_transform(x)
    if method in ("PaCMAP", "LocalMAP"):
        import pacmap

        return getattr(pacmap, method)(random_state=seed).fit_transform(x)
    if method == "TriMap":
        import trimap

        np.random.seed(seed)
        return trimap.TRIMAP(verbose=False).fit_transform(x)
    if method == "PHATE":
        import phate

        return phate.PHATE(random_state=seed, verbose=0, n_jobs=1).fit_transform(x)
    if method == "dtSNE":
        from dtsne import dtsne

        return dtsne(x, seed, perplexity=100.0 if parameter is None else parameter)
    if method == "den-SNE":
        sys.path.insert(0, os.path.join(THIRD_PARTY, "densvis", "densne"))
        import densne

        options = {} if parameter is None else dict(dens_lambda=parameter)
        return densne.run_densne(x, randseed=seed + 1, verbose=False, **options)[0]
    if method == "DR-SNE":
        return drsne(x, seed, 0.01 if parameter is None else parameter)
    raise ValueError(method)


def drsne(x, seed, weight, neighbors=50, perplexity=50.0, iterations=1000):
    """DR-SNE. Similarities and densities come from the published code, the optimization from drsne_core.c."""
    import torch
    from sklearn.metrics import pairwise_distances
    from sklearn.neighbors import NearestNeighbors

    path = os.path.join(THIRD_PARTY, "drsne", "src", "comparison.py")
    wanted = ("compute_P", "compute_knn_density")
    parts = [f for f in ast.parse(open(path).read()).body if isinstance(f, ast.FunctionDef) and f.name in wanted]
    scope = dict(np=np, torch=torch, NearestNeighbors=NearestNeighbors)
    scope["pairwise_distances"] = lambda x, squared, n_jobs: pairwise_distances(x, metric="sqeuclidean")
    exec(compile(ast.Module(parts, []), path, "exec"), scope)
    p = np.ascontiguousarray(scope["compute_P"](x, perplexity=perplexity).numpy(), np.float32)
    density, index = scope["compute_knn_density"](x, k=neighbors)
    index = np.ascontiguousarray(index[:, 1:], np.int32)
    density = np.log(np.asarray(density, np.float32) + 1e-8).astype(np.float32)
    np.random.seed(seed)
    y = np.random.normal(0, 1e-4, size=(len(x), 2)).astype(np.float32)
    core = ctypes.CDLL(os.path.join(ROOT, "drsne_core.so")).drsne
    pointers = [a.ctypes.data_as(ctypes.c_void_p) for a in (p, index, density, y)]
    core(len(x), index.shape[1], *pointers, iterations, 50, ctypes.c_float(2.0), ctypes.c_float(weight))
    return y


def load_maps(name, sample, methods=METHODS):
    """Data and maps of one random sample. Computed maps are stored in ./cache."""
    path = f"{CACHE}/{name}-{sample}.npz"
    if os.path.exists(path):
        z = dict(np.load(path))
    else:
        x, y = load(name, sample)
        z = {"X": x, "y": y}
    missing = [m for m in methods if m not in z]
    for method in missing:
        start = time.time()
        z[method] = np.asarray(compute_map(method, z["X"], sample), float)
        z["time " + method] = time.time() - start
    if missing:
        np.savez(path, **z)
    return z


if __name__ == "__main__":
    names = sys.argv[1].split(",") if len(sys.argv) > 1 else TEST + TUNING
    samples = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else range(5)
    for sample in samples:
        for name in names:
            load_maps(name, sample)
            print(name, sample, flush=True)
