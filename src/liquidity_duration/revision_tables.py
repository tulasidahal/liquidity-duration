"""Build replacement simulation tables and tables for rate and crossing diagnostics."""

from pathlib import Path

import pandas as pd


def save(name, label, title, columns, head, rows):
    body = "\n".join([" & ".join(row) + r"\\" for row in rows])
    Path("tables", name + ".tex").write_text(
        r"\begin{table}[!htbp]\centering\small"
        + "\n"
        + r"\caption{"
        + title
        + r"}\label{tab:"
        + label
        + "}\n"
        + r"\setlength{\tabcolsep}{5pt}\begin{tabular}{"
        + columns
        + r"}\toprule"
        + "\n"
        + head
        + r"\\\midrule"
        + "\n"
        + body
        + "\n"
        + r"\bottomrule\end{tabular}\end{table}"
        + "\n"
    )


s = pd.read_csv("results/path_simulation.csv")
save(
    "paths",
    "original",
    "Simulated longest low-state runs. Each row uses 950,000 histories of length 12. Width is the mean upper minus lower endpoint in dates.",
    "lrrr",
    "Scenario & Seed & Distinct masked histories & Width",
    [
        [label, str(x.seed), f"{x.unique_words:,}", f"{x.mean_width:.6f}"]
        for label, x in zip(
            [
                "Constant hazard",
                "Increasing hazard",
                "Decreasing hazard",
                "State-dependent mask",
                "Clustered outage",
            ],
            s.itertuples(),
        )
    ],
)
s = pd.read_csv("results/hazard_summary.csv").set_index(["scenario", "model"])
rows = []
for key, label in zip(
    ["constant", "duration", "state_dependent"],
    ["Constant", "Duration-dependent", "State-dependent mask"],
):
    a = s.loc[key]
    rows.append(
        [
            label,
            str(a.paired_successes.iloc[0]) + "/200",
            *[f"{v:.6f}" for v in a.mean_hazard_rmse],
        ]
    )
save(
    "hazards",
    "rmse",
    "Mean synthetic hazard RMSE over paired successful fits. The oracle uses the generating observation probabilities.",
    "lrrr",
    "Scenario & Paired fits & Ignorable & Known mask",
    rows,
)
s = pd.read_csv("results/updated_rates.csv")
a = pd.read_csv("results/rate_checks.csv")
assert len(a) == len(s) == 10
rows = []
for u, x in zip(a.itertuples(), s.itertuples()):
    assert (u.k, u.H) == (x.k, x.H)
    f = 9 if (u.k, u.H) == (1, 20) else 6
    rows.append(
        [
            str(u.k),
            str(u.H),
            *[
                f"{v:.{f}f}"
                for v in [u.hindsight, u.primary_semi, x.r23, x.r24, x.age, x.tail]
            ],
        ]
    )
save(
    "comparators",
    "rates",
    r"Resolved Brier scores. Hindsight uses the primary test rate. The 2023 and 2024 columns use the corresponding annual rates to forecast January 2025--July 2026. Age uses pooled shrinkage and Tail uses a Weibull center for the low-state hazard.",
    "rrrrrrrr",
    r"&&\multicolumn{2}{c}{Primary panel}&\multicolumn{4}{c}{Reported volume, late}\\\cmidrule(lr){3-4}\cmidrule(lr){5-8} $k$ & $H$ & Hindsight & Age & 2023 & 2024 & Age & Tail",
    rows,
)
c = pd.read_csv("results/crossings.csv")
z = c.query("not full_horizon")
assert len(z) == 40 and (z.edges > 0).sum() == 7 and (z.strict_symbols > 0).sum() == 7
names = dict(weibull="Weibull", r23="2023 rate", r24="2024 rate")
rows = []
for x in z[z.edges > 0].itertuples():
    r = c[
        (c.full_horizon) & (c.k == x.k) & (c.H == x.H) & (c.baseline == x.baseline)
    ].iloc[0]
    assert (x.rectlo < 0) == (x.jointlo < 0) and (x.recthi < 0) == (x.jointhi < 0)
    fmt = lambda f: f"${f * 1e6:.3f}$"
    rows.append(
        [
            str(x.k),
            str(x.H),
            names[x.baseline],
            str(x.edges),
            *[fmt(f) for f in (x.rectlo, x.recthi, x.jointlo, x.jointhi)],
            f"{100 * x.width_reduction:.3f}",
        ]
    )
save(
    "crossings",
    "crossings",
    r"Strict tightening of paired Brier bounds on reported volume, January 2025--July 2026. Loss is Age minus the named reference. Multiply all four endpoints by $10^{-6}$. Edges count opposite signs on unresolved overlapping windows sharing an unknown. The last column gives the percentage reduction in width.",
    "rrlrrrrrr",
    r"$k$ & $H$ & Reference & Edges & $L_R$ & $U_R$ & $L_J$ & $U_J$ & Drop (\%)",
    rows,
)
