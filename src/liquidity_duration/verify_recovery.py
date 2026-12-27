import random
from itertools import product
from math import inf, isclose

from .recovery import (
    ages,
    fit_matched,
    forecast,
    joint_bounds,
    label_bounds,
    overlap_sign_fraction,
    scores,
)


def brute(z, o, k, H):
    s = list(z + "?" * H)
    idx = [i for i, v in enumerate(s) if v == "?"]
    lo = inf
    hi = -inf
    for v in product("AL", repeat=len(idx)):
        for i, b in zip(idx, v):
            s[i] = b
        total = sum(
            (q - int("A" * k in "".join(s[t + 1 : t + H + 1]))) ** 2
            - (p - int("A" * k in "".join(s[t + 1 : t + H + 1]))) ** 2
            for t, (p, q) in o.items()
        )
        lo = min(lo, total)
        hi = max(hi, total)
    return lo, hi


def main():
    rng = random.Random(2027)
    count = 0
    err = 0
    for n in range(1, 7):
        for zz in product("AL?", repeat=n):
            z = "".join(zz)
            if "L" not in z:
                continue
            for H in range(1, 5):
                for k in range(1, H + 1):
                    o = {
                        t: (rng.random(), rng.random())
                        for t, b in enumerate(z)
                        if b == "L"
                    }
                    a = joint_bounds(z, o, k, H)
                    b = brute(z, o, k, H)
                    e = max(abs(x - y) for x, y in zip(a, b))
                    err = max(err, e)
                    assert e < 1e-12, (z, H, k, a, b)
                    rect = [
                        [(q - y) ** 2 - (p - y) ** 2 for y in label_bounds(z, t, k, H)]
                        for t, (p, q) in o.items()
                    ]
                    assert (
                        sum(map(min, rect)) <= a[0] + 1e-12
                        and a[1] <= sum(map(max, rect)) + 1e-12
                    )
                    count += 1
    assert joint_bounds("LL?AAL", {0: (0.2, 0.8), 1: (0.8, 0.2)}, 3, 4) == (0.0, 0.0)
    assert ages("LLAL?LAL") == [0, 0, 1, 1, 0, 0, 1, 1]
    paths = [
        (
            "x",
            ["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04"],
            "ALAA",
            [0, 1, 1, 2],
        )
    ]
    m, n = fit_matched(paths)
    assert n == 2
    p = m["matched_markov"]("x", "L", 1)
    assert isclose(m["security_markov_w20"]("unseen", "L", 1), p)
    assert isclose(m["security_markov_w20"]("x", "L", 1), (1 + 20 * p) / 21)
    for h in [0.1, 0.5, 0.9]:
        for H in range(1, 8):
            assert isclose(forecast(lambda s, d: h, 1, 1, H), 1 - (1 - h) ** H)
    assert scores([(0.5, 0, 0), (0.5, 1, 1)])["bss_half"] == 0
    assert overlap_sign_fraction("LL?AAL", {0: (0.2, 0.8), 1: (0.8, 0.2)}, 4) == (1, 1)
    print(
        f"Exhaustive partial-history/configuration checks: {count}; maximum absolute unnormalized endpoint error: {err:.17g}"
    )
    print(
        "Rectangular containment, strict sustained example, known ages, matched counts, shrinkage fallback, geometric forecasts, BSS and overlap tests: PASS"
    )


if __name__ == "__main__":
    main()
