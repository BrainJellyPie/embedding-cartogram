"""Embedding cartogram: corrects the local scale of an existing two-dimensional map.

The map is treated as an elastic sheet. Every iteration compares the local radius in the data with the
local radius on the map, smooths the difference (area demand) over the sheet and moves the sheet with a
density-equalizing flow (Gastner, Seguy & More, PNAS 2018).
"""

import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import gaussian_filter, map_coordinates

from measures import log_radius, nearest_neighbors

NEIGHBORHOODS = (8, 20, 50)


def mean_log_radius(points, neighborhoods=NEIGHBORHOODS, distances=None):
    """Logarithm of the root-mean-square distance to the nearest neighbors, averaged over the neighborhood sizes."""
    if distances is None:
        distances = nearest_neighbors(points, max(neighborhoods))[0]
    return np.mean([log_radius(distances, k) for k in neighborhoods], axis=0)


def laplacian_eigenvalues(size):
    """Eigenvalues of the discrete Laplace operator with zero flux across the boundary."""
    q = 2 * (1 - np.cos(np.pi * np.arange(size) / size))
    values = q[:, None] + q[None]
    values[0, 0] = 1
    return values


def flow(points, density, steps=10):
    """Move points with the flow that makes the density on the sheet uniform (midpoint rule)."""
    size, mean = len(density), density.mean()
    coefficients = dctn(density - mean, norm="ortho") / laplacian_eigenvalues(size)
    coefficients[0, 0] = 0
    grad_x, grad_y = np.gradient(idctn(coefficients, norm="ortho"))

    def at(field, q):
        return map_coordinates(field, q.T, order=1, mode="nearest")

    def velocity(q, t):
        rho = (1 - t) * at(density, q) + t * mean
        return -np.c_[at(grad_x, q) / rho, at(grad_y, q) / rho]

    q, h = points.copy(), 1 / steps
    for s in range(steps):
        middle = np.clip(q + 0.5 * h * velocity(q, s * h), 0, size - 1)
        q = np.clip(q + h * velocity(middle, (s + 0.5) * h), 0, size - 1)
    return q


def smoothed_demand(points, demand, size, width, background):
    """Kernel average of the demand on the grid. The background constant draws empty regions toward zero."""

    def smooth(weights):
        counts = np.histogram2d(points[:, 0], points[:, 1], bins=size, range=[[-0.5, size - 0.5]] * 2, weights=weights)
        return gaussian_filter(counts[0], width)

    return smooth(demand) / (smooth(np.ones(len(points))) + background / (2 * np.pi * width * width))


def grid_size(n):
    return 512 if n <= 5000 else 1024 if n <= 25000 else 2048


def cartogram(
    data,
    embedding,
    radius=None,
    iterations=8,
    kernel_ratio=(0.6, 0.15),
    gain=0.8,
    background=0.5,
    neighborhoods=NEIGHBORHOODS,
    size=None,
    steps=10,
    limit=3.0,
    extent=0.62,
    extra=None,
):
    """Return the corrected positions of an existing map.

    data          n x d array
    embedding     n x 2 array, coordinates of the existing map
    radius        mean_log_radius(data), if already known
    kernel_ratio  first and last ratio of the kernel width to the median map radius
    extra         further positions on the sheet that move with the flow (optional)
    """
    embedding = np.asarray(embedding, float)
    n = len(embedding)
    size = size or grid_size(n)
    radius = mean_log_radius(data, neighborhoods) if radius is None else radius
    radius = radius - np.median(radius)
    low, high = embedding.min(0), embedding.max(0)
    scale = extent * size / (high - low).max()
    points = embedding if extra is None else np.r_[embedding, extra]
    points = np.clip((points - (low + high) / 2) * scale + size / 2, 0, size - 1)
    first, last = kernel_ratio
    for s in range(iterations):
        distances = nearest_neighbors(points[:n], max(neighborhoods))[0]
        map_radius = mean_log_radius(None, neighborhoods, distances)
        demand = np.clip(2 * (radius - map_radius + np.median(map_radius)), -limit, limit)
        ratio = first * (last / first) ** (s / max(iterations - 1, 1))
        width = max(np.exp(np.median(log_radius(distances, 8))) * ratio, 0.5)
        points = flow(points, np.exp(gain * smoothed_demand(points[:n], demand, size, width, background)), steps)
        center = (points[:n].min(0) + points[:n].max(0)) / 2
        shrink = min(1, 0.8 * size / np.ptp(points[:n], 0).max())
        points = np.clip((points - center) * shrink + size / 2, 0, size - 1)
    return points if extra is None else (points[:n], points[n:])


def deformation(data, embedding, radius=None, at=None, h=0.25, **options):
    """Determinant and axis ratio of the complete deformation at given positions, from finite differences."""
    embedding = np.asarray(embedding, float)
    at = embedding if at is None else at
    size = options.get("size") or grid_size(len(embedding))
    offsets = h * np.ptp(embedding, 0).max() / (options.get("extent", 0.62) * size)
    offsets = offsets * np.array([[1, 0], [-1, 0], [0, 1], [0, -1.0]])
    extra = (at[:, None] + offsets[None]).reshape(-1, 2)
    moved = cartogram(data, embedding, radius, extra=extra, **options)[1].reshape(-1, 4, 2)
    jacobian = np.stack([moved[:, 0] - moved[:, 1], moved[:, 2] - moved[:, 3]], -1) / (2 * h)
    stretch = np.linalg.svd(jacobian, compute_uv=False)
    return np.linalg.det(jacobian), stretch[:, 0] / np.maximum(stretch[:, 1], 1e-9)
