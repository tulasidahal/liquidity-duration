"""Seeded synthetic parameter recovery. Includes unsuccessful fits in the log."""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .forward import fit, hazards, pack

scenarios = ["constant", "duration", "state_dependent"]


def one(i):
    s = i // 200
    theta = np.array([-1.0, 0.0, 0.5, 0.0] if s == 0 else [-1.0, 0.45, 0.5, -0.65])
    D = 12
    h = hazards(theta, D)
    mask = np.array([0.06, 0.30] if s == 2 else [0.12, 0.12])
    rng = np.random.Generator(np.random.PCG64(51000 + i))
    x = rng.integers(0, 2, 30)
    obs = np.empty((100, 30), dtype=int)
    obs[0] = x
    d = np.zeros(30, dtype=int)
    for t in range(1, 100):
        switch = rng.random(30) < h[x, d]
        x = x ^ switch
        d = np.where(switch, 0, np.minimum(D - 1, d + 1))
        obs[t] = np.where(rng.random(30) < mask[x], 2, x)
    paths = ["".join("AL?"[j] for j in path) for path in obs.T]
    dataset = pack(paths)
    log = []
    for m, name in [(None, "ignorable"), (mask, "known_mask_oracle")]:
        th, stat = fit(dataset, D, m)
        error = np.sqrt(((hazards(th, D) - h) ** 2).mean())
        log.append(
            dict(
                scenario=scenarios[s],
                seed=51000 + i,
                model=name,
                ok=stat.success,
                iterations=stat.nit,
                message=str(stat.message),
                hazard_rmse=error,
                **{f"error_{j}": v for j, v in enumerate(th - theta)},
            )
        )
    return log


if __name__ == "__main__":
    with ProcessPoolExecutor(
        max_workers=int(sys.argv[1]) if len(sys.argv) > 1 else 2
    ) as pool:
        data = pd.DataFrame(
            [v for res in pool.map(one, range(600), chunksize=5) for v in res]
        )
    data.to_csv("results/hazard_runs.csv", index=False)
    df = (
        data[data.groupby("seed").ok.transform("all")]
        .groupby(["scenario", "model"])
        .agg(
            paired_successes=("ok", "size"),
            max_iter=("iterations", "max"),
            mean_hazard_rmse=("hazard_rmse", "mean"),
            **{f"mean_error_{i}": (f"error_{i}", "mean") for i in range(4)},
        )
    )
    df.to_csv("results/hazard_summary.csv")
    print(df.to_string())
