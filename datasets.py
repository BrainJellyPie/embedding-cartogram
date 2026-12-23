"""Public data sets. The files are expected in ./data (see download_data.sh)."""

import gzip
import os

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix, csr_matrix
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("CARTOGRAM_DATA", os.path.join(ROOT, "data"))
CACHE = os.environ.get("CARTOGRAM_CACHE", os.path.join(ROOT, "cache"))
RESULTS = os.environ.get("CARTOGRAM_RESULTS", os.path.join(ROOT, "results"))
for folder in (CACHE, RESULTS):
    os.makedirs(folder, exist_ok=True)

TUNING = ["satimage", "segmentation", "optdigits", "pendigits", "mfeat_factors", "letter", "waveform_40", "fashion"]
TEST = [
    "mnist",
    "texture",
    "mfeat_karhunen",
    "mfeat_zernike",
    "shuttle",
    "magic",
    "page_blocks",
    "spambase",
    "phoneme",
    "sleep",
    "ring",
    "pbmc3k",
    "pancreas",
    "dentate",
    "kang",
    "levine13",
]
CELLS = ["pbmc3k", "pancreas", "dentate", "kang", "levine13"]


def text(values):
    return np.array([v.decode() if isinstance(v, bytes) else str(v) for v in values])


def sparse(group, name="shape", kind=csr_matrix):
    return kind((group["data"][()], group["indices"][()], group["indptr"][()]), shape=tuple(group.attrs[name]))


def principal_components(counts, genes=2000, dimensions=50):
    """Counts per 10,000, log(1 + x), most variable genes, principal components."""
    m = csr_matrix(counts).astype(float)
    m = csr_matrix(m.multiply(1e4 / np.maximum(np.asarray(m.sum(1)).ravel(), 1)[:, None]))
    m.data = np.log1p(m.data)
    mean = np.asarray(m.mean(0)).ravel()
    variance = np.asarray(m.multiply(m).mean(0)).ravel() - mean**2
    keep = np.argsort(-variance)[:genes]
    return PCA(dimensions, random_state=0, svd_solver="randomized").fit_transform(m[:, keep].toarray())


def cells(name):
    """Principal components, labels, label names and public UMAP coordinates of a single-cell data set."""
    if name == "levine13":
        table = pd.read_csv(f"{DATA}/levine13.txt", sep="\t")
        table = table[table.label.notna()]
        labels = table.label.astype(int).values
        names = [str(v) for v in np.unique(labels)]
        return table.drop(columns="label").values, np.unique(labels, return_inverse=True)[1], names, None
    with h5py.File(f"{DATA}/{name}.h5ad", "r") as h:
        if name == "pbmc3k":
            maps, names = h["obsm"][()], text(h["uns"]["louvain_categories"][()])
            labels = np.asarray(h["obs"]["louvain"], int)
            return np.asarray(maps["X_pca"], float), labels, list(names), np.asarray(maps["X_umap"], float)
        if name in ("pancreas", "dentate"):
            counts = sparse(h["layers/spliced"], "h5sparse_shape")
            labels, names = np.asarray(h["obs"]["clusters"], int), text(h["uns"]["clusters_categories"][()])
        else:
            counts = sparse(h["X"], kind=csc_matrix).tocsr()
            labels = np.asarray(h["obs/condition/codes"][()], int)
            names = text(h["obs/condition/categories"][()])
        umap = np.asarray(h["obsm/X_umap"][()], float)
    return principal_components(counts), labels, list(names), umap


def raw_counts(name):
    """RNA counts of a single-cell data set. For the blood cells, counts are recovered from the stored log values."""
    with h5py.File(f"{DATA}/{name}.h5ad", "r") as h:
        counts = sparse(h["raw.X" if name == "pbmc3k" else "layers/spliced"], "h5sparse_shape").astype(float)
    if name == "pbmc3k":
        values = np.expm1(counts.data)
        for a, b in zip(counts.indptr[:-1], counts.indptr[1:]):
            values[a:b] = np.round(values[a:b] / values[a:b].min())
        counts.data = values
    return counts


def fashion_images(part):
    with gzip.open(f"{DATA}/fashion-{part}-x.gz") as f:
        images = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784) / 255.0
    with gzip.open(f"{DATA}/fashion-{part}-y.gz") as f:
        return images, np.frombuffer(f.read(), np.uint8, offset=8).astype(int)


def load(name, sample, n=2000):
    """Random sample of n points after the processing described in the Methods."""
    if name in CELLS:
        stored = f"{CACHE}/cells-{name}.npz"
        if not os.path.exists(stored):
            x, y = cells(name)[:2]
            np.savez(stored, X=x, y=y)
        z = np.load(stored)
        x, y = z["X"], z["y"]
    elif name == "fashion":
        x, y = fashion_images("t10k")
    else:
        table = pd.read_csv(f"{DATA}/{name}.tsv.gz", sep="\t")
        x, y = table.drop(columns="target").values.astype(float), table.target.values
    rng = np.random.default_rng(sample)
    index = rng.permutation(len(x))[:n]
    x, y = x[index], y[index]
    if name not in CELLS and name not in ("fashion", "mnist"):
        x = StandardScaler().fit_transform(x)
    if name == "mnist":
        x = x / 255.0
    unique = np.sort(np.unique(np.round(x, 9), axis=0, return_index=True)[1])
    x, y = x[unique], y[unique]
    if x.shape[1] > 50:
        x = PCA(50, random_state=0).fit_transform(x)
    return x + 1e-6 * rng.normal(size=x.shape), np.unique(y, return_inverse=True)[1]
