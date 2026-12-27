from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

r = Path("results")
for dname in ("tables", "figures"):
    Path(dname).mkdir(exist_ok=True)


def num(x):
    if not x or abs(x) >= 1e-4:
        return f"${x:.6f}$"
    m, e = f"{x:.3e}".split("e")
    return "$" + m + chr(92) + "times 10^{" + str(int(e)) + "}$"


s = pd.read_csv(r / "scores.csv", float_precision="round_trip")
j = pd.read_csv(r / "joint_overlap.csv", float_precision="round_trip")
c = pd.read_csv(r / "age_calibration.csv", float_precision="round_trip")
assert (
    len(s) == 228
    and len(j) == 20
    and (j.lower >= j.rectlo - 1e-10).all()
    and (j.upper <= j.recthi + 1e-10).all()
)
assert (j.lower <= j.upper + 1e-10).all()
v = s.query("window==60 and q==0.2 and k==3 and H==10")
print(v[["fold", "model", "n", "resolved", "brier", "logloss"]].to_string(index=False))
print(j.round(9).to_string(index=False))
t = s.query(
    "fold=='2025-2026' and k==1 and model in ['matched_markov','matched_semi_w5']"
).pivot(index=["window", "q", "H"], columns="model", values="brier")
d = (t.matched_semi_w5 - t.matched_markov).unstack()
print(d, (d < 0).sum())


def table(title, cols, head, rows):
    return (
        "\\begin{table}[!htbp]\n\\centering\\small\\caption{"
        + title
        + "}\n\\begin{tabular}{"
        + cols
        + "}\\toprule\n"
        + head
        + "\\\\\\midrule\n"
        + "\\\\\n".join(rows)
        + "\\\\\\bottomrule\n\\end{tabular}\\end{table}\n"
    )


names = [
    "Pooled Markov",
    "Age weight 1",
    "Age weight 5",
    "Age weight 20",
    "Security mass 5",
    "Security mass 20",
    "Security mass 100",
]
rows = []
for name, model in zip(names, v.model.unique()):
    g = v[v.model == model]
    rows.append(
        name
        + " & "
        + " & ".join(f"{x:.6f}" for x in g[["brier", "logloss"]].values.flatten())
    )
out = table(
    "Reported-volume sensitivity for three active dates within ten. Resolved Brier and natural-log loss are shown for 2024 and January 2025--July 2026 (late).",
    "lrrrr",
    "Model & 2024 Brier & 2024 log & Late Brier & Late log",
    rows,
)
rows = []
for a in j[j.fold == "2025-2026"].itertuples():
    rows.append(
        f"{a.k} & {a.H} & {num(a.rectlo)} & {num(a.recthi)} & {num(a.lower)} & {num(a.upper)} & {a.opposite_pairs}/{a.overlap_pairs}"
        if a.overlap_pairs
        else f"{a.k} & {a.H} & {num(a.rectlo)} & {num(a.recthi)} & {num(a.lower)} & {num(a.upper)} & ---"
    )
out += table(
    "Reported-volume panel, late period. Paired Brier envelopes and counts of opposite-sign pairs among overlapping origins sharing an unknown future position. A dash denotes no eligible pairs.",
    "rrrrrrr",
    "$k$ & $H$ & Rect. lower & Rect. upper & Joint lower & Joint upper & Opposite/total",
    rows,
)
out += table(
    "Matched first-recovery Brier contrasts on the late reported-volume panel. Entries are semi-Markov minus pooled Markov on resolved outcomes.",
    "rrrrrr",
    "$W$ & $q$ & $H=1$ & $H=5$ & $H=10$ & $H=20$",
    [
        f"{w} & {q} & " + " & ".join(f"{num(x)}" for x in a)
        for (w, q), a in d.iterrows()
    ],
)
pos = 0
for tag in ["security", "jointalt", "gridalt"]:
    pos = out.index(chr(92) + "begin{tabular}", 0 if tag == "security" else pos + 55)
    out = out[:pos] + chr(92) + "label{tab:" + tag + "}" + chr(10) + out[pos:]
Path("tables/volume.tex").write_text(out)
plt.rcParams.update({"pdf.fonttype": 42})
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
for ax, fold in zip(axs, ["2024", "2025-2026"]):
    g = c.query("fold==@fold and k==3 and H==10")
    m = g[g.model == "matched_markov"]
    a = g[g.model == "matched_semi_w5"].copy()
    a.loc[len(c)] = [
        fold,
        3,
        10,
        "pooled",
        "All",
        m.n.sum(),
        *[np.average(m[col], weights=m.n) for col in ["prediction", "lower", "upper"]],
    ]
    print(a)
    for i, b in enumerate(a.itertuples()):
        clr = "#1a5794" if b.age_bin == "All" else "#ac480a"
        ax.plot(
            [b.lower, b.upper],
            [i, i],
            marker="|",
            markersize=6,
            lw=3,
            color=clr,
            alpha=0.6,
            solid_capstyle="round",
        )
        ax.scatter(b.prediction, i, s=80 * np.sqrt(b.n / m.n.sum()), color=clr)
    ax.set_yticks(
        range(len(a)), [f"{b.age_bin}  ({b.n:,})" for b in a.itertuples()], fontsize=8
    )
    ax.invert_yaxis()
    ax.set_title("2024" if fold == "2024" else "Jan 2025 – Jul 2026")
    ax.grid(axis="x", alpha=0.2)
    ax.set_xlabel("Recovery probability")
axs[0].set_ylabel("Origin age (count)")
from matplotlib.lines import Line2D

fig.legend(
    [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#ac480a",
            label="Matched semi-Markov",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#1a5794",
            label="Pooled Markov",
        ),
    ],
    ["Matched semi-Markov", "Pooled Markov"],
    loc="outside lower center",
    ncol=2,
    frameon=False,
)
for ax in axs:
    ax.set_xlim(min(x.get_xlim()[0] for x in axs), max(x.get_xlim()[1] for x in axs))
for ext in ["pdf", "png"]:
    fig.savefig("figures/age." + ext, dpi=300, bbox_inches="tight", pad_inches=0.15)
Image.open("figures/age.png").convert("RGB").save("figures/age.png", dpi=(300, 300))
plt.close(fig)
u = pd.read_csv("results/hazard_summary.csv").pivot(
    index="scenario", columns="model", values="mean_hazard_rmse"
)
v = (
    pd.read_csv("primary/scalability.csv")
    .query("history_length==1848")
    .pivot(index="securities", columns="kernel", values="seconds")
)
fig, (l, r) = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
x = np.arange(3)
for i, (c, label, color) in enumerate(
    [
        ("ignorable", "Ignorable", "#1a5794"),
        ("known_mask_oracle", "Known mask", "#ac480a"),
    ]
):
    l.bar(
        x + (i - 0.5) * 0.36,
        u.loc[["constant", "duration", "state_dependent"], c],
        width=0.35,
        color=color,
        label=label,
    )
l.set_xticks(x, ["Constant", "Duration", "State-dependent\nmask"], fontsize=9)
l.set_ylabel("Mean hazard RMSE")
l.set_ylim(0, 0.094)
l.legend(loc="upper left", fontsize=9, frameon=False)
for c, label, color, marker in [
    ("forward_likelihood", "Forward likelihood", "#1a5794", "o"),
    ("joint_bounds", "Joint bounds", "#ac480a", "s"),
]:
    r.plot(np.arange(len(v)), v[c], marker=marker, color=color, label=label)
r.set_xticks(np.arange(len(v)), v.index)
r.set_xlabel("Synthetic securities")
r.set_yscale("log")
r.set_ylabel("Kernel time (seconds)")
r.set_ylim(0.32, 62)
r.legend(fontsize=9, frameon=False)
for ax in [l, r]:
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)
for ext in ["png", "pdf"]:
    fig.savefig(
        "figures/simulation." + ext, dpi=300, bbox_inches="tight", pad_inches=0.08
    )
Image.open("figures/simulation.png").convert("RGB").save(
    "figures/simulation.png", dpi=(300, 300)
)
