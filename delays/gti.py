"""Operations on GTI intervals ((N, 2) arrays of [start, stop])."""

import numpy as np


def normalize_gti(gti, min_length=0.0):
    """Sort, merge overlapping/contiguous intervals, drop short ones."""
    g = np.asarray(gti, dtype=float).reshape(-1, 2)
    g = g[np.isfinite(g).all(1) & (g[:, 1] > g[:, 0])]
    if g.size == 0:
        return np.zeros((0, 2))
    g = g[np.argsort(g[:, 0])]
    out = [g[0].copy()]
    for s, e in g[1:]:
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append(np.array([s, e]))
    out = np.array(out)
    return out[(out[:, 1] - out[:, 0]) >= min_length]


def intersect_gti(a, b):
    a, b = normalize_gti(a), normalize_gti(b)
    out = []
    i = j = 0
    while i < len(a) and j < len(b):
        s = max(a[i, 0], b[j, 0])
        e = min(a[i, 1], b[j, 1])
        if e > s:
            out.append([s, e])
        if a[i, 1] < b[j, 1]:
            i += 1
        else:
            j += 1
    return np.array(out).reshape(-1, 2)


def clip_gti(gti, tmin, tmax):
    return intersect_gti(gti, [[tmin, tmax]])


def complement_gti(gti, tmin, tmax):
    """Parts of [tmin, tmax] NOT covered by the GTIs."""
    g = clip_gti(gti, tmin, tmax)
    out = []
    cur = tmin
    for s, e in g:
        if s > cur:
            out.append([cur, s])
        cur = max(cur, e)
    if cur < tmax:
        out.append([cur, tmax])
    return np.array(out).reshape(-1, 2)


def gti_exposure(gti):
    g = np.asarray(gti).reshape(-1, 2)
    return float(np.sum(g[:, 1] - g[:, 0]))
