"""Check all new claims using only the aggregate exports."""

import numpy as np
import pandas as pd


def read(name):
    return pd.read_csv("results/" + name + ".csv", float_precision="round_trip")


c = read("crossings")
assert len(c) == 80 and not c.duplicated(["k", "H", "baseline", "full_horizon"]).any()
assert (c.n > 0).all()
assert np.max(np.abs(c.rectlo + c.gaplo - c.jointlo)) < 1e-13
assert np.max(np.abs(c.recthi - c.gaphi - c.jointhi)) < 1e-13
assert c[["gaplo", "gaphi"]].min().min() > -1e-12
for trim, count in [(False, 7), (True, 6)]:
    d = c[c.full_horizon == trim]
    strict = d[["gaplo", "gaphi"]].max(axis=1) > 1e-10
    assert strict.sum() == count and (strict == (d.edges > 0)).all()
    print("Complete horizon required", trim, "strict", count, "of", len(d))
z = c[~c.full_horizon]
assert (z.n == 31419).all()
assert (np.sign(z.rectlo) == np.sign(z.jointlo)).all()
assert (np.sign(z.recthi) == np.sign(z.jointhi)).all()
assert round(z.width_reduction.max() * 100, 2) == 12.49
assert ((z.k > 1) & (z.edges > 0)).sum() == 1
e = read("component_checks")
assert len(e) == 8 and e.error.max() < 2e-18
assert (e[e.k == 3].assignments == 8).all()
rates = read("updated_rates")
v = read("rate_checks")
assert (rates.age < rates.r23).sum() == 7 and (rates.age < rates.r24).sum() == 6
for col, yr in [("r23", "23"), ("r24", "24")]:
    a = rates["ones" + yr] / rates["n" + yr]
    np.testing.assert_allclose(
        rates[col],
        v.late_rate * (1 - v.late_rate) + (a - v.late_rate) ** 2,
        rtol=0,
        atol=3e-12,
    )
assert np.max(np.abs(rates.age - v.late_semi)) < 1e-12
b = read("updated_calibration").query("first==11").set_index("model")
assert (b.n == 676).all() and (b.lower == b.upper).all()
assert b.loc["age", "pred"] > b.loc["tail", "pred"] > b.loc["tail", "upper"]
f = read("hazard_runs")
assert len(f) == 1200 and f.ok.sum() == 1198 and f.iterations.max() < 80
t = f[f.groupby("seed").ok.transform("all")]
assert len(t) == 1196
m = t[t.scenario == "state_dependent"].groupby("model").hazard_rmse.mean()
assert round(100 * (1 - m.known_mask_oracle / m.ignorable), 2) == 62.75
assert read("path_simulation").histories.sum() == 4750000
print("All checks passed on supplied results")
