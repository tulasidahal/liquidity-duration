"""Aggregate-only checks. No estimation, predictions or market records required."""

from pathlib import Path

import pandas as pd


def read(name):
    return pd.read_csv(name + ".csv", float_precision="round_trip")


key = ["model", "persistence", "horizon"]
m = read("primary/model_comparison").set_index(key).sort_index()
r = read("primary/recomputed_scores").set_index(key).sort_index()
assert m.index.equals(r.index) and len(m) == 100
diff = (m - r).drop(columns="mean_prediction").abs().max().max()
assert diff < 1.4e-13 and (m.mean_prediction - r.mean_prediction).abs().max() < 1e-12
print((m - r).abs().max())
b = (
    read("primary/paired_bounds")
    .query("model=='matched_semi' and baseline=='matched_markov'")
    .sort_values(key)
)
x = read("primary/recomputed_paired").sort_values(key[1:])
assert len(b) == len(x) == 10 and (b.rectangular_upper < 0).all()
err = abs(
    b[["resolved_delta", "rectangular_lower", "rectangular_upper"]].values
    - x[["delta", "lower", "upper"]].values
).max()
assert err < 6.3e-15
print(
    f"Primary saved comparisons, 100 score rows, max abs {diff:.5g}, 10 paired rows {err:.5g}"
)
j = read("results/joint_overlap")
assert (j.opposite_pairs == 0).all() and len(j) == 20
jd = max(abs(j.lower - j.rectlo).max(), abs(j.upper - j.recthi).max())
print(f"Volume joint vs rectangular, max absolute difference {jd:.5g}")
c = read("primary/forecast_calibration").rename(
    columns={
        "persistence": "k",
        "horizon": "H",
        "observed_lower": "lower",
        "observed_upper": "upper",
    }
)
a = read("results/age_calibration")
s = read("results/scores").query("window==60 and q==0.2")


def counts(data, n, resolved):
    # Recover integer counts within each bin, checking agreement across models.
    data = data.copy()
    for v in ("lower", "upper"):
        raw = data.n * data[v]
        assert abs(raw - raw.round()).max() < 1e-7
        data[v] = raw.round().astype(int)
    totals = data.groupby("model")[["n", "lower", "upper"]].sum()
    assert (totals.n == n).all() and (
        totals.n - totals.upper + totals.lower == resolved
    ).all()
    assert totals.lower.nunique() == 1
    return int(totals.lower.iloc[0])


rows = []
for (k, h), g in c.groupby(["k", "H"]):
    f = m.loc["matched_semi", k, h]
    l = counts(g, f.origins, f.resolved)
    z = l / f.resolved
    p = m.loc["matched_markov", k, h]
    assert (
        abs(p.complete_case_brier - (z * (1 - z) + (z - p.mean_prediction) ** 2))
        < 1e-11
    )
    item = dict(
        k=k,
        H=h,
        primary_ones=l,
        primary_resolved=int(f.resolved),
        primary_rate=z,
        hindsight=z * (1 - z),
        primary_semi=f.complete_case_brier,
    )
    for fold, tag in [("2024", "early"), ("2025-2026", "late")]:
        sub = s[(s.fold == fold) & (s.k == k) & (s.H == h)].set_index("model")
        bins = a[(a.fold == fold) & (a.k == k) & (a.H == h)]
        v = sub.loc["matched_semi_w5"]
        l = counts(bins, v.n, v.resolved)
        z = l / v.resolved
        item.update(
            {tag + "_ones": l, tag + "_resolved": int(v.resolved), tag + "_rate": z}
        )
        p = bins[bins.model == "matched_markov"].prediction.mean()
        assert (
            abs(sub.loc["matched_markov"].brier - (z * (1 - z) + (z - p) ** 2)) < 1e-11
        )
    item["lagged"] = z * (1 - z) + (z - item["early_rate"]) ** 2
    item["late_semi"] = v.brier
    rows.append(item)
d = pd.DataFrame(rows)
d.to_csv("results/rate_checks.csv", index=False)
print(
    d[
        [
            "k",
            "H",
            "primary_rate",
            "hindsight",
            "primary_semi",
            "early_rate",
            "late_rate",
            "lagged",
            "late_semi",
        ]
    ].to_string(index=False, float_format=lambda v: f"{v:.9f}")
)
print(
    "Semi lower Brier than hindsight / lagged rate:",
    (d.primary_semi < d.hindsight).sum(),
    (d.late_semi < d.lagged).sum(),
)
if Path("tables").exists():
    with open("tables/rates.tex", "w") as out:
        print(
            r"""\begin{table}[!htbp]\centering\small
\caption{Resolved Brier loss against constant forecasts. The primary reference uses its own test rate in hindsight. The reported-volume reference uses the 2024 rate to predict January 2025--July 2026. Age denotes the matched semi-Markov model with weight 5. Rates and losses use resolved labels within each period.}\label{tab:rates}
\setlength{\tabcolsep}{5pt}
\begin{tabular}{rr rrr rrrr}\toprule
&&\multicolumn{3}{c}{Primary panel}&\multicolumn{4}{c}{Reported volume}\\
\cmidrule(lr){3-5}\cmidrule(lr){6-9}
$k$&$H$&Test rate&Hindsight&Age&2024 rate&Late rate&Lagged&Age\\\midrule""",
            file=out,
        )
        for row in rows:
            print(
                f"{row['k']} & {row['H']} & "
                + " & ".join(
                    f"{row[name]:.{9 if row['H'] == 20 and row['k'] == 1 and name in ('primary_semi', 'hindsight') else 6}f}"
                    for name in [
                        "primary_rate",
                        "hindsight",
                        "primary_semi",
                        "early_rate",
                        "late_rate",
                        "lagged",
                        "late_semi",
                    ]
                )
                + r" \\",
                file=out,
            )
        print(r"\bottomrule\end{tabular}\end{table}", file=out)
# Check all ten primary matched reductions and all forty bootstrap interval signs.
a1 = m.loc["matched_semi"].complete_case_brier
a0 = m.loc["matched_markov"].complete_case_brier
pct = (100 * (a0 - a1) / a0).round(2)
assert pct.tolist() == [3.42, 4.84, 1.30, 0.02, 14.69, 15.85, 5.77, 4.93, 13.03, 13.08]
assert abs((a1 - a0).values - b.resolved_delta.values).max() < 2e-12
assert len(b.dropna(subset=["joint_lower", "joint_upper"])) == 4
assert (
    max(
        (b.joint_lower - b.rectangular_lower).abs().max(),
        (b.joint_upper - b.rectangular_upper).abs().max(),
    )
    < 1.4e-15
)
e = read("primary/statistical_inference").query(
    "model=='matched_semi' and baseline=='matched_markov'"
)
assert len(e) == 40 and (e.valid_reps == 1000).all()
assert (e.upper < 0).groupby([e.persistence, e.horizon]).sum().tolist() == [
    4,
    4,
    2,
    0,
    4,
    4,
    4,
    4,
    4,
    4,
]
assert e.groupby("block_length").blocks.min().tolist() == [43, 22, 11, 8]
g = a.query("fold=='2025-2026' and model=='matched_semi_w5' and k==3 and H==10")
assert len(g) == 7 and (g.prediction > g.upper).all()
print(
    "Primary reductions, rectangular dominance, first-recovery joint agreement, 40 block intervals and seven late age bins: PASS"
)
