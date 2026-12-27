"""Exact shared-history recovery envelopes and matched hazard estimators."""

from collections import defaultdict
from math import inf, log, log1p


def joint_bounds(history, origins, k, H):
    """history: A,L,?; origins: zero-based index -> (baseline, alternative).
    Returns unnormalized extrema. Only two O(kH) layers are allocated.
    """
    if not 1 <= k <= H or not origins:
        raise ValueError("require 1 <= k <= H and nonempty origins")
    n = len(history)
    for t, (p, q) in origins.items():
        if not 0 <= t < n or history[t] != "L" or not (0 <= p <= 1 and 0 <= q <= 1):
            raise ValueError("invalid origin or probability")
    lower = {(0, H): 0.0}
    upper = lower.copy()
    for t in range(n + H - 1, -1, -1):
        b = history[t] if t < n else "?"
        if b not in "AL?" or len(b) != 1:
            raise ValueError("invalid state")
        allowed = "AL" if b == "?" else b
        next_lower, next_upper = {}, {}
        for (run, offset), minimum in lower.items():
            # Score the future suffix before prepending the origin.
            y = int(offset < H)
            cost = 0.0
            if t in origins:
                p, q = origins[t]
                cost = (q - y) ** 2 - (p - y) ** 2
            for a in allowed:
                if a == "L":
                    state = (0, min(offset + 1, H))
                elif run == k - 1:
                    state = (k - 1, k - 1)
                else:
                    state = (run + 1, min(offset + 1, H))
                next_lower[state] = min(next_lower.get(state, inf), minimum + cost)
                next_upper[state] = max(
                    next_upper.get(state, -inf), upper[run, offset] + cost
                )
        lower, upper = next_lower, next_upper
    return min(lower.values()), max(upper.values())


def label_bounds(history, t, k, H):
    window = "".join(history[t + 1 : t + H + 1])
    window += "?" * (H - len(window))
    run = "A" * k
    return int(run in window.replace("?", "L")), int(run in window.replace("?", "A"))


def ages(z, cap=60):
    """Age zero denotes an unresolved onset, including after a gap."""
    a = [0] * len(z)
    for t in range(1, len(z)):
        if z[t] in "AL" and z[t - 1] in "AL":
            if z[t] != z[t - 1]:
                a[t] = 1
            elif a[t - 1]:
                a[t] = min(cap, a[t - 1] + 1)
    return a


def fit_matched(paths, weights=(1, 5, 20), security_weights=(5, 20, 100), cap=60):
    """paths: (symbol, dates, states, known ages); dates ISO; training only.
    Counts are matched across all estimators. Positive weights are fixed prior masses.
    """
    pooled = defaultdict(lambda: [0, 0])
    byage = defaultdict(lambda: [0, 0])
    bysec = defaultdict(lambda: [0, 0])
    for sym, dates, z, a in paths:
        for t in range(len(z) - 1):
            if dates[t + 1] > "2023-12-31":
                break
            if a[t] and z[t + 1] in "AL":
                for cnt in (pooled[z[t]], byage[z[t], a[t]], bysec[sym, z[t]]):
                    cnt[0] += int(z[t] != z[t + 1])
                    cnt[1] += 1
    p = {s: (pooled[s][0] + 0.5) / (pooled[s][1] + 1) for s in "AL"}
    if any(w <= 0 for w in (*weights, *security_weights)):
        raise ValueError("positive weights required")

    def rates(counts, key, s, w):
        c, n = counts.get(key, (0, 0))
        return (c + w * p[s]) / (n + w)

    models = {"matched_markov": lambda sym, s, d: p[s]}
    for w in weights:
        models[f"matched_semi_w{w}"] = lambda sym, s, d, w=w: rates(
            byage, (s, min(d, cap)), s, w
        )
    for w in security_weights:
        models[f"security_markov_w{w}"] = lambda sym, s, d, w=w: rates(
            bysec, (sym, s), s, w
        )
    return models, sum(n for c, n in pooled.values())


def forecast(h, age, k, H, cap=60):
    """Absorb probability at the first completed active streak."""
    if not 1 <= k <= H or k > cap or not 1 <= age <= cap:
        raise ValueError("invalid argument")
    remaining = {("L", age): 1.0}
    success = 0.0
    for _ in range(H):
        nxt = defaultdict(float)
        for (s, d), m in remaining.items():
            prob = h(s, d)
            if not 0 <= prob <= 1:
                raise ValueError("invalid hazard")
            for ss, dd, v in (
                (s, min(d + 1, cap), m * (1 - prob)),
                ("A" if s == "L" else "L", 1, m * prob),
            ):
                if ss == "A" and dd >= k:
                    success += v
                else:
                    nxt[ss, dd] += v
        remaining = nxt
    return min(1.0, max(0.0, success))


def scores(rows, eps=1e-12):
    """Rows (p,lower,upper); BSS vs fixed 0.5 on resolved outcomes.
    Log-loss is clipped explicitly, not applied to Brier loss.
    """
    n = nr = 0
    br = ll = blo = bhi = llo = lhi = 0.0
    for p, l, u in rows:
        if not 0 <= p <= 1 or (l, u) not in [(0, 0), (0, 1), (1, 1)]:
            raise ValueError("invalid row")
        pc = min(1 - eps, max(eps, p))
        x = [(p - y) ** 2 for y in (l, u)]
        v = [-log(pc) if y else -log1p(-pc) for y in (l, u)]
        n += 1
        blo += min(x)
        bhi += max(x)
        llo += min(v)
        lhi += max(v)
        if l == u:
            nr += 1
            br += x[0]
            ll += v[0]
    return dict(
        n=n,
        resolved=nr,
        brier=br / nr if nr else None,
        bss_half=1 - 4 * br / nr if nr else None,
        logloss=ll / nr if nr else None,
        brier_lower=blo / n if n else None,
        brier_upper=bhi / n if n else None,
        logloss_lower=llo / n if n else None,
        logloss_upper=lhi / n if n else None,
    )


def overlap_sign_fraction(history, origins, H):
    """Unique pairs of origins sharing >=1 unresolved future position,
    including appended tail. Zero contrasts count in denominator, not numerator."""
    pos = sorted(origins)
    n = len(history)
    num = den = 0
    for j, t in enumerate(pos):
        for jj in range(j + 1, len(pos)):
            u = pos[jj]
            if u >= t + H:
                break
            if any(v >= n or history[v] == "?" for v in range(u + 1, t + H + 1)):
                den += 1
                p, q = origins[t]
                r, s = origins[u]
                num += int((q - p) * (s - r) < 0)
    return num, den


def equality_certificate(history, origins, k, H):
    """Return True if the graph in Proposition 5.4 is edgeless. False is inconclusive.
    The domain is the same as joint_bounds. Origin membership must be O(1).
    """
    if not 1 <= k <= H or not origins:
        raise ValueError("invalid target or no origins")
    n = len(history)
    for t, (p, q) in origins.items():
        if not 0 <= t < n or history[t] != "L" or not (0 <= p <= 1 and 0 <= q <= 1):
            raise ValueError("invalid origin or probability")

    def prepend(b, state):
        run, end = state
        if b == "A" and run == k - 1:
            return k - 1, k - 1
        return (run + 1 if b == "A" else 0), min(end + 1, H)

    low = high = (0, H)
    next_unknown = inf
    earliest = {True: inf, False: inf}
    for t in range(n + H - 1, -1, -1):
        if t in origins and low[1] == H and high[1] < H:
            p, q = origins[t]
            if p != q:
                sign = q > p
                if earliest[not sign] <= t + H:
                    return False
                earliest[sign] = min(earliest[sign], next_unknown)
        b = history[t] if t < n else "?"
        if b not in ("?", "A", "L"):
            raise ValueError("invalid state")
        if b == "?":
            next_unknown = t
        low = prepend("L" if b == "?" else b, low)
        high = prepend("A" if b == "?" else b, high)
    return True


def survival(hazard, state, periods, cap=60):
    """Return P(T > j) for j from zero through periods."""
    if periods < 0 or cap < 1 or state not in ("L", "A"):
        raise ValueError("Invalid duration or state")
    values = [1.0]
    for age in range(1, periods + 1):
        rate = hazard(state, min(cap, age))
        if not 0 <= rate <= 1:
            raise ValueError("Invalid hazard")
        values.append(values[-1] * (1 - rate))
    return values
