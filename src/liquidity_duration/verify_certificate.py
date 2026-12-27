"""Check Proposition 5.4 with exact integer arithmetic on the probability grid i/4."""

from itertools import combinations, product

from .recovery import equality_certificate, joint_bounds


def endpoints(z, k, h, forecasts):
    # Enumerate completions including the common tail, independently of the DP.
    path = list(z + "?" * h)
    unknown = [t for t, b in enumerate(path) if b == "?"]
    windows = {t: set(range(t + 1, t + h + 1)).intersection(unknown) for t in forecasts}
    feasible = set()
    for bits in product("LA", repeat=len(unknown)):
        for i, b in zip(unknown, bits):
            path[i] = b
        feasible.add(
            tuple(int("A" * k in "".join(path[t + 1 : t + h + 1])) for t in forecasts)
        )
    y = list(zip(*feasible))
    origins = list(forecasts)
    diff = [q - p for p, q in forecasts.values()]
    J = [i for i, g in enumerate(diff) if g and min(y[i]) != max(y[i])]
    edges = [
        (i, j)
        for i, j in combinations(J, 2)
        if diff[i] * diff[j] < 0 and windows[origins[i]] & windows[origins[j]]
    ]

    def cost(i, b):
        p, q = forecasts[origins[i]]
        return (q - 4 * b) ** 2 - (p - 4 * b) ** 2

    total = [sum(cost(i, b) for i, b in enumerate(row)) for row in feasible]
    # Unnormalized quantities scaled by 16 so all comparisons are exact.
    assert equality_certificate(
        z, {t: (p / 4, q / 4) for t, (p, q) in forecasts.items()}, k, h
    ) == (not edges)
    bounds = joint_bounds(
        z, {t: (p / 4, q / 4) for t, (p, q) in forecasts.items()}, k, h
    )
    assert (min(total), max(total)) == tuple(16 * x for x in bounds)
    # Minimum-weight vertex cover by enumeration, independent of path search.
    cover = min(
        sum(abs(diff[i]) for i in subset)
        for size in range(len(J) + 1)
        for subset in combinations(J, size)
        if all(i in subset or j in subset for i, j in edges)
    )
    gaps = []
    for op in (min, max):
        rect = sum(op(cost(i, b) for b in col) for i, col in enumerate(y))
        gap = abs(op(total) - rect)
        goal = {i: int((diff[i] > 0) == (op == min)) for i in J}
        penalty = min(
            sum(8 * abs(diff[i]) for i in J if row[i] != goal[i]) for row in feasible
        )
        assert 0 <= gap == penalty <= 8 * cover
        gaps.append(gap)
    return bool(edges), tuple(gaps)


if __name__ == "__main__":
    counts = [0] * 4
    for n in range(1, 6):
        for bits in product("AL?", repeat=n):
            z = "".join(bits)
            origins = [t for t, b in enumerate(z) if b == "L"]
            if not origins:
                continue
            for pairs in product(((1, 3), (2, 1), (2, 2)), repeat=len(origins)):
                for h in range(1, 4):
                    for k in range(1, h + 1):
                        conflict, gaps = endpoints(z, k, h, dict(zip(origins, pairs)))
                        counts[2 * int(conflict) + int(any(gaps))] += 1
    print(
        "Exact graph tests:",
        sum(counts),
        "[no edge, edge] x [equal, strict on >=1 side]:",
        counts,
    )
    for k, h in [(1, 2), (3, 4), (5, 6), (5, 10), (5, 20)]:
        z = "LL?" + "A" * (k - 1) + "L" * (h - k)
        a = joint_bounds(z, {0: (0.25, 0.75), 1: (0.75, 0.25)}, k, h)
        assert a == (0.0, 0.0)
    assert endpoints("L?L???", 1, 3, {0: (1, 3), 2: (3, 1)}) == (True, (0, 0))
    print("Shared-label examples and overlap with private dates: PASS")
