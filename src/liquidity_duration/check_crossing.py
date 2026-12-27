"""Independent enumeration of all conflicting components at H=5, including the terminal tail."""

import sys
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .compare import (
    classify,
    cohort,
    fit_matched,
    forecast,
    label_bounds,
    read_volume,
    training,
    weibull,
)


def brute(z, o, k, H):
    u = z + "?" * H
    # Windows in start order have consecutive unknown sets. Merge only on shared unknowns.
    components = []
    for t, (p, q) in sorted(o.items()):
        if p == q or label_bounds(z, t, k, H) != (0, 1):
            continue
        missing = {i for i in range(t + 1, t + H + 1) if u[i] == "?"}
        if not components or not missing.intersection(components[-1][0]):
            components.append((set(), []))
        components[-1][0].update(missing)
        components[-1][1].append((t, p, q))
    neg = pos = n = trials = 0
    for sites, obs in components:
        if len({p < q for t, p, q in obs}) < 2:
            continue
        n += 1
        diffs = []
        for assignment in product("AL", repeat=len(sites)):
            d = dict(zip(sites, assignment))
            y = [
                int("A" * k in "".join(d.get(i, u[i]) for i in range(t + 1, t + H + 1)))
                for t, p, q in obs
            ]
            a = sum(2 * abs(p - q) for (_, p, q), v in zip(obs, y) if (p < q) != v)
            b = sum(2 * abs(p - q) for (_, p, q), v in zip(obs, y) if (p > q) != v)
            diffs.append((a, b))
        trials += len(diffs)
        neg += min(a for a, b in diffs)
        pos += min(b for a, b in diffs)
    return neg, pos, n, trials


if __name__ == "__main__":
    paths = classify(read_volume(Path(sys.argv[1])), 60, 0.2)
    fitted, _ = fit_matched([(s, d, z, a) for s, _, d, z, a in paths])
    w, _ = weibull(training(paths))
    late = list(cohort(paths, "2025-01-01", "2026-07-31"))
    ref = pd.read_csv("results/crossings.csv")
    rr = pd.read_csv("results/updated_rates.csv").set_index(["k", "H"])
    out = []
    for row in ref.query("H==5 and edges>0").itertuples():
        k, H = row.k, row.H

        @cache
        def pred(d):
            q = forecast(lambda s, u: fitted["matched_semi_w5"]("", s, u), d, k, H)
            p = (
                forecast(lambda s, u: w[s][u - 1], d, k, H)
                if row.baseline == "weibull"
                else rr.loc[(k, H), "rate" + row.baseline[-2:]]
            )
            return p, q

        costs = []
        for z, a, ot in late:
            o = {t: pred(a[t]) for t in ot if not row.full_horizon or t + H < len(z)}
            costs.append(brute(z, o, k, H))
        g1, g2, n, m = np.sum(costs, axis=0)
        err = max(abs(g1 / row.n - row.gaplo), abs(g2 / row.n - row.gaphi))
        assert err < 1e-13 and n > 0
        out.append(
            [
                row.baseline,
                k,
                H,
                row.full_horizon,
                int(n),
                int(m),
                g1 / row.n,
                g2 / row.n,
                err,
            ]
        )
    df = pd.DataFrame(
        out,
        columns="baseline k H full_horizon components assignments gaplo gaphi error".split(),
    )
    print(df.to_string(index=False))
    df.to_csv("results/component_checks.csv", index=False)
