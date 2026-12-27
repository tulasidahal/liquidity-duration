"""Independent exhaustive checks of occupation, episode and duration bounds."""

from itertools import groupby, product


def path_extrema(z):
    counts = {0: (0, 0)}
    low_n = high_n = low_run = high_run = lo = hi = 0
    for symbol in z:
        bits = [0, 1] if symbol == "?" else [int(symbol == "L")]
        low_n += min(bits)
        high_n += max(bits)
        low_run = (low_run + 1) * min(bits)
        high_run = (high_run + 1) * max(bits)
        lo = max(lo, low_run)
        hi = max(hi, high_run)
        counts = {
            b: (
                min(v[0] + (1 - a) * b for a, v in counts.items()),
                max(v[1] + (1 - a) * b for a, v in counts.items()),
            )
            for b in bits
        }
    return (
        (low_n, high_n),
        (min(t[0] for t in counts.values()), max(t[1] for t in counts.values())),
        (lo, hi),
    )


def reference(z):
    values = []
    for s in product(*["AL" if c == "?" else c for c in z]):
        runs = [len(list(g)) for b, g in groupby(s) if b == "L"]
        values.append((sum(runs), len(runs), max(runs, default=0)))
    return tuple((min(col), max(col)) for col in zip(*values))


if __name__ == "__main__":
    count = 0
    for n in range(1, 9):
        for z in product("AL?", repeat=n):
            assert path_extrema(z) == reference(z), z
            count += 1
    print("Proposition 5.1, partial words of lengths 1 to 8:", count, "PASS")
