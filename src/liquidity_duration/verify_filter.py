"""Enumerate short latent paths to test anchoring, emission weights and capped transitions."""

from itertools import product
from math import log

from .forward import emissions, hazards, loss, pack


def reference(z, h, e):
    total = 0
    for x in product(*[([0, 1] if c == "?" else ["AL".index(c)]) for c in z]):
        d = 0
        mass = 1.0
        for t in range(1, len(z)):
            p = h[x[t - 1], d]
            change = x[t] != x[t - 1]
            mass *= (p if change else 1 - p) * e["AL?".index(z[t]), x[t]]
            d = 0 if change else min(h.shape[1] - 1, d + 1)
        total += mass
    return -log(total)


n = 0
error = 0.0
for D in [1, 2, 4]:
    h = hazards([-0.7, 0.4, 0.5, -0.61], D)
    for m in [None, (0.2, 0.2), (0.05, 0.32)]:
        e = emissions(m)
        for t in range(5):
            for x in product("AL", *(["AL?"] * t)):
                z = "".join(x)
                v = reference(z, h, e)
                for py in (False, True):
                    error = max(error, abs(v - loss(pack([z]), h, e, py)))
                n += 1
        words = ["L?AL?", "A?", "ALLA", "A"]
        error = max(
            error, abs(loss(pack(words), h, e) - sum(reference(z, h, e) for z in words))
        )
print(n, "conditional filter checks. Max absolute error", error)
assert error < 1e-12
