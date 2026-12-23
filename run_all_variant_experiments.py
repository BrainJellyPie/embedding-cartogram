"""Variants of the embedding cartogram on t-SNE maps, one sample of each data set.

usage: python run_all_variant_experiments.py [data sets]
"""

import json
import sys

from cartogram import NEIGHBORHOODS, cartogram, mean_log_radius
from datasets import RESULTS, TEST
from mapping_methods import load_maps
from measures import Evaluation

VARIANTS = {"embedding cartogram": {}}
VARIANTS.update({f"{r} iterations": dict(iterations=r) for r in (1, 2, 3, 4, 5, 6, 12, 16, 24)})
VARIANTS.update(
    {f"{r} iterations, constant ratio": dict(iterations=r, kernel_ratio=(0.6, 0.6)) for r in (1, 2, 4, 8, 16, 24)}
)
VARIANTS.update(
    {
        f"kernel ratio from {a} to {b}": dict(kernel_ratio=(a, b))
        for a in (0.3, 0.6, 1.2, 2.4)
        for b in (0.075, 0.15, 0.3, 0.6)
        if b <= a
    }
)
VARIANTS.update(
    {
        f"gain {g}, background constant {h}": dict(gain=g, background=h)
        for g in (0.4, 0.6, 0.8, 1.0, 1.2)
        for h in (0.125, 0.25, 0.5, 1.0, 2.0)
    }
)
VARIANTS.update(
    {
        "constant ratio 0.15": dict(kernel_ratio=(0.15, 0.15)),
        "constant ratio 2.4": dict(kernel_ratio=(2.4, 2.4)),
        "without background constant": dict(background=1e-3),
        "without limits of the demand": dict(limit=50.0),
        "neighborhoods of 20 points": dict(neighborhoods=(20,)),
        "neighborhoods of 50 points": dict(neighborhoods=(50,)),
        "grid of 256 x 256": dict(size=256),
        "grid of 1024 x 1024": dict(size=1024),
    }
)

if __name__ == "__main__":
    rows = []
    for name in sys.argv[1].split(",") if len(sys.argv) > 1 else TEST:
        z = load_maps(name, 0, ["t-SNE"])
        x, y, evaluation = z["X"], z["t-SNE"].astype(float), Evaluation(z["X"], z["y"])
        rows.append(dict(data=name, variant="original t-SNE map", **evaluation.score(y)))
        for variant, options in VARIANTS.items():
            radius = mean_log_radius(x, options.get("neighborhoods", NEIGHBORHOODS))
            rows.append(dict(data=name, variant=variant, **evaluation.score(cartogram(x, y, radius, **options))))
        json.dump(rows, open(f"{RESULTS}/variants.json", "w"))
        print(name, flush=True)
