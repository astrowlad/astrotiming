"""
Adaptive light curves with N-photon bins (original `rate_evaluation`
algorithm) and their sampling on a uniform grid for the CCF.

Compared with the original version:
* same logic (bins of N new photons, final partial bin or upper limit,
  linear transitions with delta = min(distances) around the bin edge,
  single-photon case with a triangle of width T_core, tail correction);
* explicitly named parameters: [tstart, tstop] is the window on which the
  curve is built (core + T before + T after), [core_start, core_stop] is the
  "physical" interval (T90 for GRBs, or the window/GTI for persistent sources);
* the tail correction (`edge_fix`) is optional: it makes sense for transients
  with background before/after, NOT for GTI segments without padding, where it
  would modify real data;
* the complete-bin part is vectorised.
"""

from math import log
from statistics import NormalDist

import numpy as np

TOL = 1e-12


def _zero_count_upper(zero_count_sigma):
    cl = NormalDist().cdf(zero_count_sigma)
    return -log(1.0 - cl)


def adaptive_lightcurve(toa, n, tstart, tstop, core_start=None, core_stop=None,
                        edge_fix=True, zero_count_sigma=1.0):
    """
    Continuous (piecewise-linear) light curve with `n`-photon bins.

    Returns
    -------
    times, rates : np.ndarray
        Nodes of the piecewise-linear curve; times[0] = tstart, times[-1] = tstop.
    """
    n = int(n)
    if n <= 0:
        raise ValueError("n must be a positive integer")
    tstart, tstop = float(tstart), float(tstop)
    if not tstop > tstart:
        raise ValueError("tstop must be > tstart")
    core_start = tstart if core_start is None else float(core_start)
    core_stop = tstop if core_stop is None else float(core_stop)

    toa = np.asarray(toa, dtype=float)
    toa = np.sort(toa[(toa >= tstart) & (toa <= tstop)])
    count = toa.size
    ul_counts = _zero_count_upper(zero_count_sigma)

    # ---------------------------------------------------------- zero photons
    if count == 0:
        r = ul_counts / (tstop - tstart)
        return np.array([tstart, tstop]), np.array([r, r])

    # ---------------------------------------------------------- one photon
    if count == 1:
        return _single_photon_curve(float(toa[0]), tstart, tstop,
                                    core_start, core_stop, ul_counts)

    # ---------------------------------------------------------- physical bins
    n_full = count // n
    ends = toa[n - 1: n_full * n: n] if n_full else np.empty(0)
    starts = np.concatenate([[tstart], ends[:-1]]) if n_full else np.empty(0)
    dur = ends - starts
    if np.any(dur <= TOL):
        bad = np.argmax(dur <= TOL)
        raise ValueError(f"Complete bin with zero duration in [{starts[bad]}, {ends[bad]}]: "
                         "photons with identical times, reduce the resolution or increase N")
    rates = list(n / dur)
    centroids = list(toa[: n_full * n].reshape(n_full, n).mean(1)) if n_full else []
    right_edges = list(ends)
    kinds = ["complete"] * n_full
    interval_start = float(ends[-1]) if n_full else tstart
    remaining = count - n_full * n

    if remaining > 0:
        d = tstop - interval_start
        if d <= TOL:
            raise ValueError("Final partial bin with non-positive duration")
        rates.append(remaining / d)
        centroids.append(float(toa[n_full * n:].mean()))
        right_edges.append(tstop)
        kinds.append("partial")
    elif interval_start < tstop - TOL:
        d = tstop - interval_start
        rates.append(ul_counts / d)
        centroids.append(0.5 * (interval_start + tstop))
        right_edges.append(tstop)
        kinds.append("upper_limit")

    rates = np.asarray(rates, float)
    centroids = np.asarray(centroids, float)
    right_edges = np.asarray(right_edges, float)

    # ---------------------------------------------------------- transitions
    times_out = [tstart]
    rates_out = [float(rates[0])]

    def append_point(t, r):
        t = min(max(t, tstart), tstop)
        if t < times_out[-1] - TOL:
            return
        if abs(t - times_out[-1]) <= TOL:
            if abs(r - rates_out[-1]) > TOL:
                rates_out[-1] = r
            return
        times_out.append(t)
        rates_out.append(r)

    for i in range(rates.size - 1):
        lr, rr = rates[i], rates[i + 1]
        lc, rc = centroids[i], centroids[i + 1]
        boundary = right_edges[i]
        if n == 1 and kinds[i] != "upper_limit":
            prev = tstart if i == 0 else centroids[i - 1]
            dl, dr = lc - prev, rc - lc
        else:
            dl, dr = boundary - lc, rc - boundary
        delta = min(max(0.0, dl), max(0.0, dr))
        if lr < rr:
            st, sr, et, er = boundary - delta, lr, rc, rr
        elif lr > rr:
            st, sr, et, er = lc, lr, boundary + delta, rr
        else:
            st = min(max(boundary, tstart), tstop)
            if st > times_out[-1] + TOL:
                append_point(st, rates_out[-1])
            continue
        st = min(max(st, tstart), tstop)
        et = min(max(et, tstart), tstop)
        if st > times_out[-1] + TOL:
            append_point(st, rates_out[-1])
        eff = max(st, times_out[-1])
        if et <= eff + TOL:
            continue
        append_point(eff, rates_out[-1])
        append_point(et, er)

    if times_out[-1] < tstop - TOL:
        append_point(tstop, float(rates[-1]))
    else:
        times_out[-1] = tstop
        rates_out[-1] = float(rates[-1])

    t_out = np.asarray(times_out, float)
    r_out = np.asarray(rates_out, float)
    t_out[0], t_out[-1] = tstart, tstop

    if edge_fix:
        r_out = _fix_edges(t_out, r_out, tstart, tstop, core_start, core_stop)
    return t_out, r_out


def _fix_edges(t, r, tstart, tstop, core_start, core_stop):
    """Tail correction (first/last two nodes) from the original script."""
    cl, cr = max(tstart, core_start), min(tstop, core_stop)
    if cr <= cl + TOL:
        return r
    inner = (t > cl) & (t < cr)
    tt = np.concatenate([[cl], t[inner], [cr]])
    mean_core = float(np.trapz(np.interp(tt, t, r), tt) / (cr - cl))
    r = r.copy()
    rmin = float(r.min())
    li = np.arange(min(2, r.size))
    ri = np.arange(max(0, r.size - 2), r.size)
    lhigh = bool(np.any(r[li] >= mean_core))
    rhigh = bool(np.any(r[ri] >= mean_core))
    if lhigh and rhigh:
        r[np.unique(np.concatenate([li, ri]))] = rmin
    elif lhigh:
        r[li] = float(r[ri].min())
    elif rhigh:
        r[ri] = float(r[li].min())
    if r.size >= 5:
        if np.any(r[:2] > r[2]):
            r[:2] = r[2]
        if np.any(r[-2:] > r[-3]):
            r[-2:] = r[-3]
    return r


def _single_photon_curve(tp, tstart, tstop, core_start, core_stop, ul_counts):
    t_core = core_stop - core_start
    if t_core <= TOL:
        t_core = tstop - tstart
    central = 1.0 / t_core
    left = max(tstart, tp - t_core / 2.0)
    right = min(tstop, tp + t_core / 2.0)
    lz, rz = left - tstart, tstop - right
    raw_l = ul_counts / lz if lz > TOL else 0.0
    raw_r = ul_counts / rz if rz > TOL else 0.0
    lh, rh = raw_l >= central, raw_r >= central
    if lh and rh:
        ul = ul_r = 0.01 * central
    elif lh:
        ul = ul_r = raw_r
    elif rh:
        ul = ul_r = raw_l
    else:
        ul, ul_r = raw_l, raw_r
    level = min(ul, ul_r)
    pts = [(tstart, level), (left, level), (tp, central), (right, level), (tstop, level)]
    t_out, r_out = [], []
    for t, r in pts:
        if t_out and abs(t - t_out[-1]) <= TOL:
            r_out[-1] = r
            continue
        t_out.append(t)
        r_out.append(r)
    return np.asarray(t_out), np.asarray(r_out)


def uniform_grid(tstart, tstop, res):
    """Centres of bins of width `res` (as `linear_interpolator`)."""
    nb = int((tstop - tstart) / res)
    if nb < 4:
        raise ValueError(f"Resolution {res} too coarse for the window "
                         f"[{tstart}, {tstop}]")
    return tstart + (np.arange(nb) + 0.5) * res


def sample_curve(times, rates, grid):
    return np.interp(grid, times, rates)


def default_nbin(n_photons, nmax=10):
    """Rule from the original script: N = min(10, ceil(n/10))."""
    return int(min(nmax, max(1, (n_photons - 1) // 10 + 1)))


def minimal_time_scale(times, rates, nbin):
    """Minimum time scale of significant variability (as in the original script)."""
    var = np.inf
    rel = 1.0 / np.sqrt(nbin)
    for i in range(1, len(times) - 1):
        dp = rates[i] - rates[i - 1]
        df = rates[i + 1] - rates[i]
        if dp > 0 and df < 0:
            ep = np.hypot(rel * rates[i], rel * rates[i - 1])
            ef = np.hypot(rel * rates[i], rel * rates[i + 1])
            if dp > ep and abs(df) > ef:
                var = min(var, times[i + 1] - times[i - 1])
    if not np.isfinite(var) and len(times) > 1:
        var = float(np.min(np.diff(times)))
    return float(var)
