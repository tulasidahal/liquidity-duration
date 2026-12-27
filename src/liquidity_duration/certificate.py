"""Bound both endpoint gaps from marginal and paired Brier widths at constant p."""

from fractions import Fraction as F
from itertools import product

import pandas as pd


def check():
    cases = 0
    # Per-label inequalities imply the sum bounds by linearity.
    for x, y in product(range(101), repeat=2):
        p, q = F(x, 100), F(y, 100)
        left = 2 * max(0, q - p)
        W = 2 * abs(p - q)
        P = abs(1 - 2 * p)
        Q = abs(1 - 2 * q)
        if p >= F(1, 2):
            assert left <= (W - P + Q) / 2
        if p > F(1, 2):
            assert left <= (P + Q - W) * (1 - p) / (2 * p - 1)
        if p <= F(1, 2) and q <= F(1, 2):
            assert left <= (W + P - Q) / 2
        cases += 1
    print("Exact rational grid:", cases)


def audit():
    models = pd.read_csv(
        "primary/model_comparison.csv", float_precision="round_trip"
    ).set_index(["model", "persistence", "horizon"])
    comparison = pd.read_csv(
        "primary/paired_bounds.csv", float_precision="round_trip"
    ).query('model=="matched_semi" and baseline=="matched_markov" and persistence>1')
    m = models.loc["matched_semi"]
    eps = 1e-10
    factor = (m.loc[(5, 5), "mean_prediction"] + eps) / (
        m.loc[(1, 1), "mean_prediction"] - eps
    )
    assert factor < 0.5 and m.origins.nunique() == 1
    print("Upper bound on the four active stays:", factor)
    rows = []
    for b in comparison.itertuples():
        k, H = b.persistence, b.horizon
        P = models.loc["matched_markov", k, H]
        Q = models.loc["matched_semi", k, H]
        assert (
            P.origins == Q.origins == b.origins
            and P.resolved == Q.resolved == b.resolved
        )
        p = P.mean_prediction - eps
        wp = P.brier_upper - P.brier_lower
        wq = Q.brier_upper - Q.brier_lower
        w = b.rectangular_upper - b.rectangular_lower
        if p > 0.5:
            value = min(
                (w - wp + wq + 6 * eps) / 2,
                (1 - p) / (2 * p - 1) * (wp + wq - w + 6 * eps),
            )
        else:
            assert (k, H) == (5, 5) and p + 2 * eps < 0.5
            value = (w + wp - wq + 6 * eps) / 2
        assert 0 <= value < 2.1e-9
        l, h = b.rectangular_lower, b.rectangular_upper
        assert round(l - eps, 6) == round(l + eps + value, 6)
        assert round(h + eps, 6) == round(h - eps - value, 6)
        rows.append(
            dict(
                k=k,
                H=H,
                epsilon=eps,
                Markov=P.mean_prediction,
                WP=wp,
                WQ=wq,
                WR=w,
                gap_ceiling=value,
                joint_lo_min=l - eps,
                joint_lo_max=l + eps + value,
                joint_hi_min=h - eps - value,
                joint_hi_max=h + eps,
                lower_6=f"{l:.6f}",
                upper_6=f"{h:.6f}",
            )
        )
    df = pd.DataFrame(rows)
    print(df[["k", "H", "gap_ceiling", "lower_6", "upper_6"]])
    df.to_csv("results/primary_certificate.csv", index=False)
    fits = pd.read_csv("primary/model_diagnostics.csv")
    g = fits[fits.model.str.startswith("forward_")]
    assert (
        len(g) == 6
        and g.success.all()
        and g.iterations.max() < 80
        and g.message.str.contains("RELATIVE REDUCTION").all()
    )
    print(g[["model", "iterations"]])


if __name__ == "__main__":
    check()
    audit()
