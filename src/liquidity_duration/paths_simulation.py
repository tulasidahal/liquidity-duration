"""Fully specified replacement for the historical width experiment, Table 2."""

import csv
from collections import Counter
from functools import lru_cache
from itertools import groupby

import numpy as np

from .verify_paths import path_extrema


@lru_cache(None)
def exact(word):
    # Independent enumeration with shared subproblems, at most 3**12 words.
    if "?" in word:
        a, b = [exact(word.replace("?", v, 1)) for v in "AL"]
        return tuple(
            min(x, y) if j % 2 == 0 else max(x, y) for j, (x, y) in enumerate(zip(a, b))
        )
    runs = [len(list(g)) for v, g in groupby(word) if v == "L"]
    return tuple(
        x for x in (sum(runs), len(runs), max(runs, default=0)) for _ in (0, 1)
    )


def simulate(j):
    rng = np.random.Generator(np.random.PCG64(41000 + j))
    codes = Counter()
    width = 0
    n = 0
    cut = np.power(3, np.arange(12))
    for block in range(19):
        size = 50_000
        r = rng.random((12, size))
        islow = np.empty(r.shape, dtype=bool)
        islow[0] = r[0] < 0.5
        age = np.ones(size, dtype=int)
        for t in range(1, 12):
            p = [0.25, np.minimum(0.85, 0.08 * age), 0.5 / np.sqrt(age), 0.25, 0.25][j]
            change = r[t] < np.where(islow[t - 1], p, 0.25)
            islow[t] = islow[t - 1] ^ change
            age = np.where(change, 1, age + 1)
        mask = rng.random(r.shape) < np.where(islow & (j == 3), 0.50, 0.15)
        if j == 4:
            start = rng.integers(0, 9, size)
            mask[start + np.arange(4)[:, None], np.arange(size)] = True
        encoded = cut @ np.where(mask, 2, islow.astype(int))
        codes.update(encoded.tolist())
        n += size
    for code, count in codes.items():
        word = "".join("AL?"[code // i % 3] for i in cut)
        endpoints = tuple(y for x in path_extrema(word) for y in x)
        assert endpoints == exact(word)
        width += count * (endpoints[5] - endpoints[4])
    return n, len(codes), width, width / n


if __name__ == "__main__":
    with open("results/path_simulation.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "scenario",
                "seed",
                "histories",
                "unique_words",
                "total_width",
                "mean_width",
            ]
        )
        for j, name in enumerate(
            ["constant", "increasing", "decreasing", "state-dependent", "outage"]
        ):
            a = simulate(j)
            print(name, a, flush=True)
            w.writerow([name, 41000 + j, *a])
