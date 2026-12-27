"""Reported-volume comparisons with the same cutoff, and diagnostic benchmark pairs."""

import sys
from bisect import bisect_left, bisect_right
from functools import cache
from math import fsum
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .recovery import (
    equality_certificate,
    fit_matched,
    forecast,
    joint_bounds,
    label_bounds,
    overlap_sign_fraction,
    scores,
)
from .rerun import classify
from .volume import read_volume

TARGETS = [(k, H) for k in (1, 3, 5) for H in (1, 5, 10, 20) if k <= H]
CUT = "2023-12-31"
OPT = {"ftol": 1e-12, "gtol": 1e-7, "maxiter": 80}


def training(paths):
    counts = {s: np.zeros((60, 2), int) for s in "AL"}
    for sym, seg, d, z, a in paths:
        for t in range(bisect_right(d, CUT) - 1):
            if a[t] and z[t + 1] != "?":
                counts[z[t]][a[t] - 1, int(z[t] != z[t + 1])] += 1
    return counts


def weibull(counts, decreasing=True):
    curves = {}
    log = []
    for s, C in counts.items():

        def hazard(v):
            lam, shape = np.exp(v)
            return -np.expm1(-lam * np.diff(np.arange(61.0) ** shape))

        def obj(v):
            h = hazard(v)
            return (
                -(C[:, 1] @ np.log(h) + C[:, 0] @ np.log1p(-h))
                if decreasing
                else -(
                    C[:, 1] @ np.log(h)
                    - C[:, 0]
                    @ (np.exp(v[0]) * np.diff(np.arange(61.0) ** np.exp(v[1])))
                )
            )

        res = minimize(
            obj,
            [-0.5, -0.3],
            method="L-BFGS-B",
            bounds=[(-8, 2), (-4, 0 if decreasing else 1)],
            options=OPT,
        )
        if not res.success:
            raise RuntimeError(res.message)
        curves[s] = hazard(res.x)
        log.append(
            dict(
                state=s,
                scale=np.exp(res.x[0]),
                shape=np.exp(res.x[1]),
                n=C.sum(),
                iterations=res.nit,
                loss=res.fun,
            )
        )
    return curves, log


def cohort(paths, start, end):
    for sym, seg, d, z, a in paths:
        n = bisect_right(d, end)
        ot = [t for t in range(bisect_left(d, start), n) if z[t] == "L" and a[t]]
        if ot:
            yield z[:n], a, ot


def rate(data, k, H):
    known = [
        l
        for z, a, ot in data
        for t in ot
        for l, u in [label_bounds(z, t, k, H)]
        if l == u
    ]
    return sum(known), len(known)


def endpoints(z, o, k, H):
    # Remove fixed terms before optimization. Solve the remaining suffixes together.
    low = []
    high = []
    fixed = []
    uncertain = {}
    for t, (p, q) in o.items():
        l, u = label_bounds(z, t, k, H)
        cost = [(q - y) ** 2 - (p - y) ** 2 for y in (l, u)]
        low.append(min(cost))
        high.append(max(cost))
        if l != u and p != q:
            uncertain[t] = (p, q)
        else:
            fixed.append(cost[0])
    lo, hi = fsum(low), fsum(high)
    if not uncertain:
        return [len(o), 0, 0, 0, lo, hi, lo, hi, 0, 0]
    edges, shared = overlap_sign_fraction(z, uncertain, H)
    assert equality_certificate(z, o, k, H) == (edges == 0)
    start = min(uncertain)
    a, b = joint_bounds(
        z[start : max(uncertain) + H + 1],
        {t - start: v for t, v in uncertain.items()},
        k,
        H,
    )
    jl, jh = a + fsum(fixed), b + fsum(fixed)
    assert jl >= lo - 1e-10 and jh <= hi + 1e-10
    if edges == 0:
        assert abs(jl - lo) + abs(jh - hi) < 1e-10
    return [
        len(o),
        len(uncertain),
        edges,
        shared,
        lo,
        hi,
        jl,
        jh,
        int(jl - lo > 1e-10 or hi - jh > 1e-10),
        int(edges > 0),
    ]


def run(paths, out, verify=False):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    counts = training(paths)
    models, n = fit_matched([(s, d, z, a) for s, _, d, z, a in paths])
    assert n == sum(c.sum() for c in counts.values())
    w, params = weibull(counts)
    pd.DataFrame(params).to_csv(out / "prior_fit.csv", index=False)
    c = counts["L"]
    h = (c[:, 1] + 5 * w["L"]) / (c.sum(axis=1) + 5)
    age = lambda s, d: models["matched_semi_w5"]("", s, d)
    laws = {
        "age": age,
        "weibull": lambda s, d: w[s][d - 1],
        "tail": lambda s, d: h[d - 1] if s == "L" else age(s, d),
    }
    pd.DataFrame(
        [
            dict(
                age=d,
                n=c[d - 1].sum(),
                flat=age("L", d),
                prior=w["L"][d - 1],
                tail=h[d - 1],
            )
            for d in range(1, 61)
        ]
    ).to_csv(out / "prior_hazards.csv", index=False)
    early = [
        list(cohort(paths, str(y) + "-01-01", str(y) + "-12-31")) for y in (2023, 2024)
    ]
    late = list(cohort(paths, "2025-01-01", "2026-07-31"))
    data = []
    comp = []
    strata = []
    for k, H in TARGETS:

        @cache
        def probs(d):
            return {name: forecast(law, d, k, H) for name, law in laws.items()}

        r, s = rate(early[0], k, H)
        u, v = rate(early[1], k, H)
        const = {"r23": r / s, "r24": u / v}
        pre = {d: {**probs(d), **const} for d in range(1, 61)}
        rec = dict(
            k=k, H=H, ones23=r, n23=s, ones24=u, n24=v, rate23=r / s, rate24=u / v
        )
        for name in ["age", "weibull", "tail", "r23", "r24"]:
            rows = [
                (pre[a[t]][name], *label_bounds(z, t, k, H), a[t])
                for z, a, ot in late
                for t in ot
            ]
            sc = scores(row[:3] for row in rows)
            rec.update(n=sc["n"], resolved=sc["resolved"])
            rec[name] = sc["brier"]
            rec[name + "_mean"] = np.mean([row[0] for row in rows])
            if (k, H) == (3, 10):
                for left, right in [
                    (1, 1),
                    (2, 2),
                    (3, 3),
                    (4, 4),
                    (5, 5),
                    (6, 10),
                    (11, 60),
                ]:
                    group = [(p, l, u) for p, l, u, d in rows if left <= d <= right]
                    if not group:
                        continue
                    pred, lwr, upr = np.mean(group, axis=0)
                    strata.append(
                        dict(
                            model=name,
                            first=left,
                            last=right,
                            pred=pred,
                            lower=lwr,
                            upper=upr,
                            **scores(group),
                        )
                    )
            if name == "age":
                continue
            for trim in [False, True]:
                totals = []
                for z, a, ot in late:
                    o = {
                        t: (pre[a[t]][name], pre[a[t]]["age"])
                        for t in ot
                        if not trim or t + H < len(z)
                    }
                    if o:
                        totals.append(endpoints(z, o, k, H))
                N, U, E, S, l1, h1, l2, h2, changed, overlap = [
                    fsum(c) for c in zip(*totals)
                ]
                comp.append(
                    dict(
                        k=k,
                        H=H,
                        baseline=name,
                        full_horizon=trim,
                        n=int(N),
                        unresolved_nonties=int(U),
                        edges=int(E),
                        overlap=int(S),
                        symbols_with_edges=int(overlap),
                        strict_symbols=int(changed),
                        rectlo=l1 / N,
                        recthi=h1 / N,
                        jointlo=l2 / N,
                        jointhi=h2 / N,
                        gaplo=(l2 - l1) / N,
                        gaphi=(h1 - h2) / N,
                        width_reduction=(h1 - l1 - h2 + l2) / (h1 - l1),
                    )
                )
        data.append(rec)
        print("completed", k, H, flush=True)
    df = pd.DataFrame(data)
    if verify:
        ref = pd.read_csv("results/rate_checks.csv")
        for col, key in [
            ("r24", "lagged"),
            ("rate24", "early_rate"),
            ("age", "late_semi"),
            ("n24", "early_resolved"),
            ("resolved", "late_resolved"),
        ]:
            np.testing.assert_allclose(df[col], ref[key], atol=1e-12, rtol=0)
    df.to_csv(out / "updated_rates.csv", index=False)
    pd.DataFrame(comp).to_csv(out / "crossings.csv", index=False)
    pd.DataFrame(strata).to_csv(out / "updated_calibration.csv", index=False)


if __name__ == "__main__":
    panel = read_volume(Path(sys.argv[1]))
    run(classify(panel, 60, 0.2), sys.argv[2], True)
