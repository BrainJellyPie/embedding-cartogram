"""Five alternative corrections of an existing map. All corrections use the same local radii of the data."""

import numba
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors

from cartogram import flow, mean_log_radius, smoothed_demand


def fit_to_sheet(embedding, size, extent=0.62):
    embedding = np.asarray(embedding, float)
    low, high = embedding.min(0), embedding.max(0)
    return (embedding - (low + high) / 2) * extent * size / (high - low).max() + size / 2


def area_demand(points, radius):
    r = mean_log_radius(points)
    return np.clip(2 * (radius - np.median(radius) - r + np.median(r)), -3, 3)


def cluster_rescaling(data, embedding, radius, seed=0):
    """Every cluster of the map is scaled about its center."""
    y = np.asarray(embedding, float)
    c = HDBSCAN(min_cluster_size=max(15, len(y) // 60)).fit_predict(y)
    if c.max() < 1:
        c = KMeans(8, n_init=3, random_state=seed).fit_predict(y)
    if (c < 0).any():
        nearest = NearestNeighbors(n_neighbors=1).fit(y[c >= 0]).kneighbors(y[c < 0], return_distance=False)[:, 0]
        c[c < 0] = c[c >= 0][nearest]
    w = radius - mean_log_radius(y)
    w, out = w - np.median(w), y.copy()
    for q in range(c.max() + 1):
        center = y[c == q].mean(0)
        out[c == q] = center + np.exp(np.median(w[c == q])) * (y[c == q] - center)
    return out


def circular_cartogram(data, embedding, radius, iterations=300):
    """A disc per point with a radius proportional to the data radius. Overlapping discs are moved apart."""
    y = fit_to_sheet(embedding, 1.0)
    a = np.exp(radius - np.median(radius))
    a *= np.sqrt(np.exp(2 * mean_log_radius(y)).sum() / (a**2).sum()) * 0.5
    a, z = np.minimum(a, np.quantile(a, 0.99)), y.copy()
    for t in range(iterations):
        d, i = NearestNeighbors(n_neighbors=25).fit(z).kneighbors(z)
        d, i = d[:, 1:], i[:, 1:]
        overlap = a[:, None] + a[i] - d
        hit = overlap > 0
        if not hit.any():
            break
        direction = (z[:, None] - z[i]) / np.maximum(d, 1e-9)[..., None]
        share = a[i] / (a[:, None] + a[i])
        push = (direction * (np.where(hit, overlap, 0) * share)[..., None]).sum(1)
        z += 0.5 * push / np.maximum(hit.sum(1), 1)[:, None] + 0.02 * (y - z) * (t < iterations * 0.8)
    return z


@numba.njit(fastmath=True)
def cell_forces(points, centers, radii, mass):
    out = np.zeros_like(points)
    for i in range(len(points)):
        for q in range(len(centers)):
            x, y = points[i, 0] - centers[q, 0], points[i, 1] - centers[q, 1]
            d = np.sqrt(x * x + y * y) + 1e-9
            h = d / radii[q]
            force = mass[q] / h if h > 1 else mass[q] * h * h * (4 - 3 * h)
            out[i, 0] += force * x / d
            out[i, 1] += force * y / d
    return out


def rubber_sheet_cartogram(data, embedding, radius, cells=40, iterations=30, size=256):
    """Continuous area cartogram of Dougenik, Chrisman & Niemeyer on square cells."""
    y = fit_to_sheet(embedding, size)
    w = area_demand(y, radius)

    def smooth(weights):
        counts = np.histogram2d(y[:, 0], y[:, 1], bins=cells, range=[[0, size]] * 2, weights=weights)
        return gaussian_filter(counts[0], 1.0)

    target = np.exp(smooth(w) / (smooth(np.ones(len(y))) + 0.05))
    target = (target / target.sum() * size * size).ravel()
    edges = np.linspace(0, size, cells + 1)
    corners = np.stack(np.meshgrid(edges, edges, indexing="ij"), -1).reshape(-1, 2)
    q = np.arange((cells + 1) ** 2).reshape(cells + 1, cells + 1)
    index = np.stack([q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]], -1).reshape(-1, 4)
    points = np.r_[y, corners]
    for _ in range(iterations):
        k = points[len(y) :][index]
        area = 0.5 * (k[..., 0] * np.roll(k[..., 1], -1, 1) - np.roll(k[..., 0], -1, 1) * k[..., 1]).sum(1)
        area = np.maximum(np.abs(area), 1e-6)
        radii = np.sqrt(area / np.pi)
        damping = 1 + (np.maximum(area, target) / np.minimum(area, target)).mean()
        points = points + cell_forces(points, k.mean(1), radii, np.sqrt(target / np.pi) - radii) / damping
    return points[: len(y)]


def pointwise_descent(data, embedding, radius, iterations=400, k=15, weight=0.002, step=0.03):
    """Gradient descent (Adam) on the positions of the individual points."""
    y = fit_to_sheet(embedding, 1.0)
    y = y / np.exp(np.median(mean_log_radius(y)))
    z, target = y.copy(), radius - np.median(radius)
    m, v = np.zeros_like(z), np.zeros_like(z)
    pull = weight / np.mean(np.exp(2 * target)) ** 0.5
    for t in range(1, iterations + 1):
        if t % 10 == 1:
            i = NearestNeighbors(n_neighbors=k + 1).fit(z).kneighbors(z, return_distance=False)[:, 1:]
        difference = z[:, None] - z[i]
        q = (difference**2).sum(-1).mean(1) + 1e-12
        e = 0.5 * np.log(q)
        e = e - e.mean() - target + target.mean()
        c = (e / q / k)[:, None, None] * difference
        g = c.sum(1)
        np.add.at(g, i.ravel(), -c.reshape(-1, 2))
        g = g + pull * (z - y)
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        z = z - step * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    return z


def single_pass_flow(data, embedding, radius, size=384, width=3.0):
    """Density-equalizing flow applied once with a fixed kernel width."""
    y = fit_to_sheet(embedding, size)
    return flow(y, np.exp(smoothed_demand(y, area_demand(y, radius), size, width, 0.2)), 40)


CORRECTIONS = {
    "Cluster rescaling": cluster_rescaling,
    "Circular cartogram": circular_cartogram,
    "Rubber-sheet cartogram": rubber_sheet_cartogram,
    "Pointwise descent": pointwise_descent,
    "Single-pass flow": single_pass_flow,
}
