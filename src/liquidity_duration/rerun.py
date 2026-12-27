"""Rerun on an authorized prepared clock panel; never reconstruct unknowns from prices alone."""

import argparse
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .recovery import (
    ages,
    fit_matched,
    forecast,
    joint_bounds,
    label_bounds,
    overlap_sign_fraction,
    scores,
)


def classify(rows, W, q):
    paths = []
    for (sym, seg), g in rows.groupby(["symbol", "segment"], sort=False):
        g = g.sort_values("date")
        dates = g.date.tolist()
        qty = g.quantity.to_numpy(float)
        threshold = (
            pd.Series(qty).shift().rolling(W, min_periods=10).quantile(q).to_numpy()
        )
        z = np.where(
            np.isnan(qty) | np.isnan(threshold),
            "?",
            np.where(qty < threshold, "L", "A"),
        )
        paths.append((str(sym), str(seg), dates, "".join(z), ages(z)))
    return paths


def run(panel, out):
    summaries = []
    diagnostics = []
    joints = []
    for W in (20, 60, 120, 252):
        for q in (0.1, 0.2, 0.3):
            main = (W, q) == (60, 0.2)
            paths = classify(panel, W, q)
            models, count = fit_matched(
                [(s, d, z, a) for s, _, d, z, a in paths],
                weights=(1, 5, 20) if main else (5,),
                security_weights=(5, 20, 100) if main else (),
            )
            configs = [
                (k, H)
                for k in ((1, 3, 5) if main else (1,))
                for H in (1, 5, 10, 20)
                if H >= k
            ]
            folds = ("2024", "2025-2026") if main else ("2025-2026",)
            for fold in folds:
                start, end = (
                    ("2024-01-01", "2024-12-31")
                    if fold == "2024"
                    else ("2025-01-01", "2026-11-24")
                )
                for k, H in configs:
                    aggreg = defaultdict(list)
                    bins = defaultdict(list)
                    jn = [0.0, 0.0, 0, 0, 0, 0.0, 0.0]

                    @lru_cache(None)
                    def pred(model, sym, age):
                        return forecast(
                            lambda s, d: models[model](sym, s, d), age, k, H
                        )

                    for sym, seg, dates, z, a in paths:
                        n = sum(d <= end for d in dates)
                        z = z[:n]
                        o = {}
                        for t in range(n):
                            if not start <= dates[t] <= end or z[t] != "L" or not a[t]:
                                continue
                            l, u = label_bounds(z, t, k, H)
                            for name in models:
                                p = pred(
                                    name,
                                    sym if name.startswith("security") else "",
                                    1 if "markov" in name else a[t],
                                )
                                aggreg[name].append((p, l, u))
                                if main:
                                    b = (
                                        str(a[t])
                                        if a[t] <= 5
                                        else "6-10"
                                        if a[t] <= 10
                                        else "11+"
                                    )
                                    bins[name, b].append((p, l, u))
                            o[t] = (
                                pred("matched_markov", "", a[t]),
                                pred("matched_semi_w5", "", a[t]),
                            )
                            p0, p1 = o[t]
                            cost = [(p1 - y) ** 2 - (p0 - y) ** 2 for y in (l, u)]
                            jn[5] += min(cost)
                            jn[6] += max(cost)
                        if o and main:
                            lo, hi = joint_bounds(z[: max(o) + H + 1], o, k, H)
                            num, den = overlap_sign_fraction(z, o, H)
                            jn[0] += lo
                            jn[1] += hi
                            jn[2] += len(o)
                            jn[3] += num
                            jn[4] += den
                    for name, x in aggreg.items():
                        summaries.append(
                            dict(
                                window=W,
                                q=q,
                                fold=fold,
                                k=k,
                                H=H,
                                model=name,
                                training_transitions=count,
                                **scores(x),
                            )
                        )
                    for (name, b), x in bins.items():
                        diagnostics.append(
                            dict(
                                fold=fold,
                                k=k,
                                H=H,
                                model=name,
                                age_bin=b,
                                n=len(x),
                                prediction=np.mean([v[0] for v in x]),
                                lower=np.mean([v[1] for v in x]),
                                upper=np.mean([v[2] for v in x]),
                            )
                        )
                    if main and jn[2]:
                        joints.append(
                            dict(
                                fold=fold,
                                k=k,
                                H=H,
                                lower=jn[0] / jn[2],
                                upper=jn[1] / jn[2],
                                rectlo=jn[5] / jn[2],
                                recthi=jn[6] / jn[2],
                                origins=jn[2],
                                opposite_pairs=jn[3],
                                overlap_pairs=jn[4],
                                fraction=jn[3] / jn[4] if jn[4] else None,
                            )
                        )
            print("completed", W, q, count, flush=True)
    for name, rows in [
        ("scores", summaries),
        ("age_calibration", diagnostics),
        ("joint_overlap", joints),
    ]:
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if not a.panel.is_file():
        p.error("authorized prepared clock panel missing")
    if a.output.exists():
        p.error("output directory already exists; refusing overwrite")
    x = pd.read_csv(a.panel, dtype={"symbol": str, "segment": str, "date": str})
    required = {"symbol", "segment", "date", "quantity"}
    if (
        not required <= set(x)
        or x[list(required - {"quantity"})].isna().any().any()
        or x.duplicated(["symbol", "segment", "date"]).any()
    ):
        p.error("expected unique symbol,segment,date and quantity columns")
    if not x.date.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        p.error("ISO dates required")
    x.quantity = pd.to_numeric(x.quantity, errors="raise")
    if (x.quantity.dropna() <= 0).any() or not np.isfinite(x.quantity.dropna()).all():
        p.error("quantity must be positive corroborated or blank")
    a.output.mkdir(parents=True)
    (a.output / "input_manifest.json").write_text(
        json.dumps(
            {
                "sha256": hashlib.sha256(a.panel.read_bytes()).hexdigest(),
                "rows": len(x),
                "note": "user-supplied authorized panel; new implementation, compare baseline before adopting",
            },
            indent=2,
        )
    )
    run(x, a.output)


if __name__ == "__main__":
    main()
