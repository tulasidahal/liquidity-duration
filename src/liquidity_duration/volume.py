import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .rerun import run


def read_volume(file):
    rows = []
    for line in file.open():
        if not line.startswith("("):
            continue
        r = next(
            csv.reader(
                [line.strip()[1:-2]],
                quotechar="'",
                skipinitialspace=True,
                escapechar=chr(92),
            )
        )
        if len(r) != 10:
            raise ValueError("Expected ten fields")
        if "2018-10-01" <= r[1] <= "2026-11-24" and r[2] not in ("", "NULL"):
            rows.append((r[1], r[2], r[7]))
    x = pd.DataFrame(rows, columns=["date", "symbol", "quantity"])
    pd.to_datetime(x.date, format="%Y-%m-%d")
    x.quantity = pd.to_numeric(x.quantity, errors="coerce")
    x = x[
        ~x.duplicated(["date", "symbol"], keep=False)
        & (x.quantity > 0)
        & np.isfinite(x.quantity)
    ]
    v = x.pivot(index="date", columns="symbol", values="quantity")
    v = (
        v.where(v.notna().cummax(), -1)
        .stack(future_stack=True)
        .reset_index(name="quantity")
    )
    v = v[v.quantity != -1].copy()
    v["segment"] = 0
    print(
        hashlib.sha256(file.read_bytes()).hexdigest(),
        len(rows),
        len(x),
        len(v),
        v.date.nunique(),
        v.symbol.nunique(),
        v.date.min(),
        v.date.max(),
        flush=True,
    )
    return v


if __name__ == "__main__":
    file = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(exist_ok=False)
    run(read_volume(file), out)
