"""Measures of local area, neighborhoods, labels and distances for two-dimensional maps."""

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import Delaunay
from scipy.stats import rankdata
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors


def nearest_neighbors(points, k):
    """Distances and indices of the k nearest neighbors, without the point itself."""
    distances, indices = NearestNeighbors(n_neighbors=k + 1).fit(points).kneighbors(points)
    return distances[:, 1:], indices[:, 1:]


def log_radius(distances, k):
    """Logarithm of the root-mean-square distance to the k nearest neighbors."""
    return 0.5 * np.log((distances[:, :k] ** 2).mean(1) + 1e-24)


def log2_area(points, k=30):
    return 2 * log_radius(nearest_neighbors(points, k)[0], k) / np.log(2)


class Evaluation:
    """Scores of maps of one data set."""

    def __init__(self, data, labels=None, k_max=100, triplets=20000, seed=0):
        self.labels, self.n = labels, len(data)
        self.distances, self.neighbors = nearest_neighbors(data, k_max)
        self.triplets = np.random.default_rng(seed).integers(0, self.n, (triplets, 3))
        self.order = self._closer(data)
        d = pairwise_distances(data)
        np.fill_diagonal(d, -1)
        order = np.argsort(d, 1)
        self.ranks = np.empty((self.n, self.n), np.int32)
        self.ranks[np.arange(self.n)[:, None], order] = np.arange(self.n)

    def _closer(self, points):
        a, b, c = self.triplets.T
        return np.linalg.norm(points[a] - points[b], axis=1) < np.linalg.norm(points[a] - points[c], axis=1)

    def score(self, embedding, k=15, neighborhoods=(10, 30, 100)):
        embedding, n = np.asarray(embedding, float), self.n
        distances, neighbors = nearest_neighbors(embedding, max(neighborhoods))
        rows, near, out = np.arange(n)[:, None], neighbors[:, :k], {}
        in_data = np.zeros((n, n), bool)
        in_data[rows, self.neighbors[:, :k]] = True
        out["neighbor preservation"] = in_data[rows, near].mean()
        excess = np.maximum(self.ranks[rows, near] - k, 0).sum()
        out["trustworthiness"] = 1 - 2 / (n * k * (2 * n - 3 * k - 1)) * excess
        for q in neighborhoods:
            in_radius, map_radius = log_radius(self.distances, q) / np.log(2), log_radius(distances, q) / np.log(2)
            deviation = 2 * (map_radius - in_radius)
            deviation = np.abs(deviation - np.median(deviation))
            out[f"area error, k={q}"] = 2 ** np.median(deviation)
            out[f"90th-percentile area error, k={q}"] = 2 ** np.quantile(deviation, 0.9)
            out[f"radius correlation, k={q}"] = np.corrcoef(in_radius, map_radius)[0, 1]
            out[f"slope, k={q}"] = np.polyfit(in_radius, map_radius, 1)[0]
        out["triplet accuracy"] = (self._closer(embedding) == self.order).mean()
        if self.labels is not None:
            votes = [np.bincount(self.labels[p]).argmax() for p in near]
            out["label accuracy"] = np.mean(np.array(votes) == self.labels)
        return {name: float(value) for name, value in out.items()}


def neighbor_retention(before, after, k=15):
    a, b = nearest_neighbors(before, k)[1], nearest_neighbors(after, k)[1]
    return float(np.mean([len(np.intersect1d(p, q)) for p, q in zip(a, b)]) / k)


def flipped_triangles(before, after):
    """Share of the triangles between neighboring points whose orientation is reversed."""
    t = Delaunay(before).simplices

    def sign(p):
        u, v = p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]
        return np.sign(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])

    return float((sign(before) != sign(after)).mean())


def displacement(a, b):
    """Root-mean-square distance after the best translation, rotation, reflection and scaling."""
    a, b = a - a.mean(0), b - b.mean(0)
    a, b = a / np.sqrt((a**2).sum()), b / np.sqrt((b**2).sum())
    return float(np.sqrt(max(1 - np.linalg.svd(a.T @ b, compute_uv=False).sum() ** 2, 0)))


def ellipse_area(embedding, labels, keep=0.9):
    """Area of the covariance ellipse at two standard deviations for every group."""
    out = []
    for c in np.unique(labels):
        q = embedding[labels == c]
        d = np.linalg.norm(q - np.median(q, 0), axis=1)
        determinant = np.linalg.det(np.cov(q[d <= np.quantile(d, keep)].T))
        out.append(4 * np.pi * np.sqrt(max(determinant, 1e-300)))
    return np.array(out)


def disc_area(embedding, labels, pixels=700):
    """Area covered by equal discs around the points of every group, in units of the disc area."""
    unit = np.exp(np.median(log_radius(nearest_neighbors(embedding, 8)[0], 8)))
    low, high = embedding.min(0) - 2 * unit, embedding.max(0) + 2 * unit
    scale, extent = pixels / (high - low).max(), (high - low).max()
    if extent * 2.5 / unit < 4000:
        scale = max(scale, 2.5 / unit)
    shape = np.ceil((high - low) * scale).astype(int) + 1
    position = np.round((embedding - low) * scale).astype(int)
    pad, out = int(np.ceil(unit * scale)) + 2, []
    for c in np.unique(labels):
        q = position[labels == c]
        a, b = np.maximum(q.min(0) - pad, 0), np.minimum(q.max(0) + pad + 1, shape)
        empty = np.ones(b - a, bool)
        empty[tuple((q - a).T)] = False
        out.append((distance_transform_edt(empty) <= unit * scale).sum() / (np.pi * (unit * scale) ** 2))
    return np.array(out)


def signed_rank_test(differences):
    """Two-sided signed-rank P value from the complete null distribution, with average ranks for ties."""
    d = np.asarray(differences, float)
    d = d[d != 0]
    ranks = np.round(2 * rankdata(np.abs(np.round(d, 12)))).astype(int)
    positive, counts = ranks[d > 0].sum(), np.zeros(ranks.sum() + 1)
    counts[0] = 1
    for r in ranks:
        shifted = counts.copy()
        shifted[r:] += counts[: len(counts) - r]
        counts = shifted
    return min(1.0, 2 * counts[: min(positive, ranks.sum() - positive) + 1].sum() / counts.sum())
