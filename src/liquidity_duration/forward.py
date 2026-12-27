"""Conditional age-state likelihood. Each input word starts at a known age-one state."""

import ctypes
from pathlib import Path

import numpy as np
from numpy.ctypeslib import ndpointer
from scipy.optimize import minimize
from scipy.special import expit

shared = Path(__file__).resolve().with_name("filter.so")
fast = None
if shared.is_file():
    lib = ctypes.CDLL(str(shared))
    fast = lib.scaled_loss
    fast.restype = ctypes.c_double
    fast.argtypes = [
        ndpointer(np.int8, 1, flags="C_CONTIGUOUS"),
        ndpointer(np.int32, 1, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        ndpointer(np.float64, 2, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        ndpointer(np.float64, 2, flags="C_CONTIGUOUS"),
    ]


def hazards(theta, D):
    a, b, c, d = theta
    x = np.log(np.arange(1, D + 1))
    return expit(np.stack([a + b * x, c + d * x]))


def emissions(mask):
    if mask is None:
        return np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    a, b = mask
    if not (0 < a < 1 and 0 < b < 1):
        raise ValueError("Mask outside (0,1)")
    return np.array([[1.0 - a, 0.0], [0.0, 1.0 - b], [a, b]])


def pack(words):
    if not words or any(not z or z[0] not in "AL" for z in words):
        raise ValueError("Missing anchor")
    offsets = np.cumsum([0] + list(map(len, words)), dtype=np.int64)
    if offsets[-1] >= 2**31:
        raise ValueError("Split input into batches")
    data = np.array(["AL?".index(c) for z in words for c in z], dtype="int8")
    return data, offsets.astype("int32")


def loss(packed, h, e, python=False):
    data, bounds = packed
    if fast is not None and not python:
        return fast(data, bounds, len(bounds) - 1, h, h.shape[1], e)
    total = 0.0
    for i, j in zip(bounds, bounds[1:]):
        v = np.zeros_like(h)
        v[data[i], 0] = 1
        for b in data[i + 1 : j]:
            w = np.zeros_like(v)
            w[:, 0] = (v * h).sum(axis=1)[::-1]
            stays = v * (1.0 - h)
            w[:, 1:] += stays[:, :-1]
            w[:, -1] += stays[:, -1]
            w *= e[b, :, None]
            scale = w.sum()
            if scale <= 0:
                return np.inf
            total -= np.log(scale)
            v = w / scale
    return total


def fit(packed, D, mask=None, duration=True):
    def expand(x):
        return x if duration else np.array([x[0], 0.0, x[1], 0.0])

    e = emissions(mask)

    def obj(x):
        return loss(packed, hazards(expand(x), D), e)

    bounds = [(-12, 12), (-5, 5)] * 2 if duration else [(-12, 12)] * 2
    initial = np.array([-0.8, 0.0, 0.2, 0.0] if duration else [-0.8, 0.2])
    result = minimize(
        obj,
        initial,
        method="L-BFGS-B",
        bounds=bounds,
        options=dict(ftol=1e-10, gtol=1e-6, maxiter=80, eps=1e-7),
    )
    return expand(result.x), result


def anchored(paths, cutoff):
    from bisect import bisect_right

    words = []
    for _, _, dates, z, _ in paths:
        n = bisect_right(dates, cutoff)
        for t in range(1, n):
            if z[t - 1 : t + 1] in ("AL", "LA"):
                if t + 1 < n:
                    words.append(z[t:n])
                break
    return words
