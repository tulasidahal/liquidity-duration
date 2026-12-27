"""Independent implementation from an audited security-day ledger, including a mock ledger."""

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from .compare import CUT, TARGETS, endpoints, training, weibull
from .forward import anchored, fit, hazards, pack
from .recovery import fit_matched, forecast, label_bounds, scores
from .rerun import classify
from .verify_paths import path_extrema

START = "2025-01-01"
END = "2026-11-24"


def mock():
    # Generated from ordinary business dates with no exchange input.
    rng = np.random.default_rng(61000)
    records = []
    for d in pd.bdate_range("2022-10-03", "2025-06-30").strftime("%Y-%m-%d"):
        for j in range(12):
            if rng.random() < 0.04:
                continue
            x = int(rng.lognormal(6 + j / 8, 1))
            records.append(
                [
                    d,
                    "mock" + str(j),
                    1,
                    1,
                    x,
                    10 * x,
                    x + int(rng.random() < 0.02),
                    int(rng.random() < 0.015),
                ]
            )
    return pd.DataFrame(
        records,
        columns="date symbol source_count count quantity turnover raw_volume quarantine".split(),
    )


def prepare(x):
    # Quarantine and exact deduplication are upstream of this daily ledger.
    x = x[x.date.between("2018-10-01", END)].copy()
    if x.duplicated(["date", "symbol"]).any():
        raise ValueError("Ledger has duplicate keys")
    if x.groupby("date").source_count.nunique().ne(1).any():
        raise ValueError("Inconsistent daily clock")
    dates = sorted(x.loc[x.source_count > 0, "date"].unique())
    ok = (
        (x.source_count > 0)
        & (x["count"] > 0)
        & (x.quantity > 0)
        & (x.turnover > 0)
        & (x.quarantine == 0)
        & (x.raw_volume == x.quantity)
    )
    ok &= np.isfinite(x[["quantity", "turnover", "raw_volume"]]).all(axis=1)
    v = (
        x.loc[ok & x.symbol.notna()]
        .pivot(index="date", columns="symbol", values="quantity")
        .reindex(dates)
    )
    z = (
        v.where(v.notna().cummax(), -1)
        .stack(future_stack=True)
        .reset_index(name="quantity")
    )
    z = z[z.quantity != -1].copy()
    z["segment"] = 0
    return z


def stratified(panel, paths, base):
    median = panel[panel.date <= CUT].groupby("symbol").quantity.median().dropna()
    cuts = median.quantile([1 / 3, 2 / 3]).values
    group = {i: int(np.searchsorted(cuts, v)) for i, v in median.items()}
    maps = {}
    for g in range(3):
        subset = [(i, d, z, a) for i, _, d, z, a in paths if group.get(i) == g]
        m, n = fit_matched(subset)
        if n:
            maps[g] = m["matched_markov"]
    return lambda i, s, d: maps.get(group.get(i), base)(i, s, d)


def fit_all(panel, paths):
    m, n = fit_matched(
        [(i, d, z, a) for i, _, d, z, a in paths], weights=(5,), security_weights=()
    )
    w, stats = weibull(training(paths), decreasing=False)
    m["weibull"] = lambda i, s, d: w[s][d - 1]
    m["volume_strata"] = stratified(panel, paths, m["matched_markov"])
    words = anchored(paths, CUT)
    if not words:
        raise ValueError("No anchored training paths")
    data = pack(words)
    r = sum(z.count("?") for z in words) / sum(len(z) - 1 for z in words)
    fits = []
    for rho in [None, 0.5, 2.0]:
        mask = (
            None
            if rho is None
            else (np.clip(r, 0.005, 0.45), np.clip(rho * max(0.005, r), 0.005, 0.95))
        )
        for duration in [False, True]:
            label = ("ignorable" if rho is None else str(rho)) + (
                "_age" if duration else "_markov"
            )
            theta, state = fit(data, 60, mask, duration)
            fits.append(
                dict(
                    model=label,
                    nll=state.fun,
                    ok=state.success,
                    nit=state.nit,
                    message=str(state.message),
                    count=n,
                    anchored=len(words),
                    mask=None if mask is None else tuple(map(float, mask)),
                    theta=theta.tolist(),
                )
            )
            if state.success:
                m[label] = lambda i, s, d, h=hazards(theta, 60): h["AL".index(s), d - 1]
    return m, stats, fits


def resample(loss, seed=2027):
    rng = np.random.default_rng(seed)
    for b in [10, 20, 40, 60]:
        blocks = np.add.reduceat(loss, np.arange(0, len(loss), b), axis=0)
        draws = blocks[rng.integers(0, len(blocks), size=(1000, len(blocks)))].sum(
            axis=1
        )
        good = draws[:, 1] > 0
        if good.any():
            lo, hi = np.quantile(draws[good, 0] / draws[good, 1], [0.025, 0.975])
            yield dict(
                block=b, blocks=len(blocks), valid=good.sum(), lower=lo, upper=hi
            )


def evaluate(panel, out):
    paths = classify(panel, 60, 0.20)
    models, weib, diag = fit_all(panel, paths)
    pd.DataFrame(weib).to_csv(out / "weibull.csv", index=False)
    pd.DataFrame(diag).to_csv(out / "forward.csv", index=False)
    dates = sorted(panel.loc[panel.date.between(START, END), "date"].unique())
    if not dates:
        raise ValueError("No test dates")
    day = {v: i for i, v in enumerate(dates)}
    anchors = []
    extremes = defaultdict(list)
    last_positive = {
        (str(i), str(j)): v
        for (i, j), v in panel.dropna(subset=["quantity"])
        .groupby(["symbol", "segment"])
        .date.max()
        .items()
    }
    for sym, seg, d, z, a in paths:
        n = bisect_right(d, END)
        last = bisect_right(d, last_positive.get((sym, seg), ""))
        for key, stop in [("cutoff", n), ("last", last), ("plus20", min(n, last + 20))]:
            extremes[key].append([v for x in path_extrema(z[:stop]) for v in x])
        ot = [t for t in range(bisect_left(d, START), n) if z[t] == "L" and a[t]]
        if ot:
            anchors.append((sym, d, z[:n], a, ot))
    if not anchors:
        raise ValueError("No known-age low origins")
    stats = []
    for key, v in extremes.items():
        arr = np.array(v)
        stats.append([key, *arr[:, :4].sum(axis=0), *arr[:, 4:].max(axis=0)])
    pd.DataFrame(
        stats,
        columns=[
            "window",
            "occ_lo",
            "occ_hi",
            "episodes_lo",
            "episodes_hi",
            "long_lo",
            "long_hi",
        ],
    ).to_csv(out / "paths.csv", index=False)
    results = []
    contrast = []
    blocks = []
    bins = []
    pairs = [("matched_markov", "matched_semi_w5"), ("weibull", "matched_semi_w5")]
    pairs += [
        (m + "_markov", m + "_age")
        for m in ("ignorable", "0.5", "2.0")
        if m + "_age" in models and m + "_markov" in models
    ]
    for k, H in TARGETS:

        @cache
        def pred(sym, d):
            return {
                key: forecast(lambda s, u: model(sym, s, u), d, k, H)
                for key, model in models.items()
            }

        samples = defaultdict(list)
        per_date = {pair: np.zeros((len(dates), 2)) for pair in pairs}
        totals = {pair: np.zeros(10) for pair in pairs}
        for i, dt, z, a, ot in anchors:
            local = {pair: {} for pair in pairs}
            for t in ot:
                fs = pred(i, a[t])
                l, u = label_bounds(z, t, k, H)
                for m, x in fs.items():
                    samples[m].append((x, l, u))
                for pair in pairs:
                    p, q = map(fs.get, pair)
                    local[pair][t] = (p, q)
                    if l == u:
                        per_date[pair][day[dt[t]]] += [(q - l) ** 2 - (p - l) ** 2, 1]
            for pair in pairs:
                totals[pair] += endpoints(z, local[pair], k, H)
        for model, rows in samples.items():
            results.append(dict(k=k, H=H, model=model, **scores(rows)))
            v = np.array(rows)
            for b in range(10):
                arr = v[np.minimum(9, (v[:, 0] * 10).astype(int)) == b]
                if len(arr):
                    bins.append([k, H, model, b, len(arr), *arr.mean(axis=0)])
        for (p, q), v in totals.items():
            key = dict(k=k, H=H, baseline=p, alternative=q)
            n, u, e, o, l, h, j, t, _, _ = v
            contrast.append(
                dict(
                    **key,
                    origins=n,
                    edges=e,
                    rectlo=l / n,
                    recthi=h / n,
                    jointlo=j / n,
                    jointhi=t / n,
                )
            )
            blocks.extend(dict(**key, **row) for row in resample(per_date[p, q]))
    for name, rows in [
        ("scores", results),
        ("paired", contrast),
        ("bootstrap", blocks),
    ]:
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)
    pd.DataFrame(bins, columns="k H model bin n prediction lower upper".split()).to_csv(
        out / "calibration.csv", index=False
    )
    print(
        len(panel),
        "panel rows,",
        len(models),
        "successful models,",
        len(contrast),
        "paired bounds",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--mock", action="store_true")
    group.add_argument("--ledger", type=Path)
    group.add_argument("--panel", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arg = parser.parse_args()
    if arg.panel:
        panel = pd.read_csv(
            arg.panel, dtype={"symbol": str, "segment": str, "date": str}
        )
        if panel.duplicated(["symbol", "segment", "date"]).any():
            raise ValueError("Repeated key")
        if (panel.quantity.dropna() <= 0).any():
            raise ValueError("Use blank for unknown")
        panel = panel[panel.date.between("2018-10-01", END)].copy()
    else:
        panel = prepare(
            mock()
            if arg.mock
            else pd.read_csv(arg.ledger, dtype={"symbol": str, "date": str})
        )
    if arg.output.exists():
        raise FileExistsError(arg.output)
    arg.output.mkdir(parents=True)
    evaluate(panel, arg.output)
