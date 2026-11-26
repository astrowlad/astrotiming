"""
Features of a burst used to learn the hand-made choices of the analysis
(N photons per bin, CCF resolution, fit width of the auto-correlation peak).

Everything is computed as delays_v3 does it: adaptive N-photon light curves,
MDP splits into disjoint halves (a curve is never correlated with itself),
mean CCF of the splits. The same function is used to build the training set and,
inside the pipeline, to predict the parameters of a new burst.
"""
import numpy as np

from .ccf import ccf
from .lightcurve import adaptive_lightcurve, minimal_time_scale, sample_curve, uniform_grid

MAX_GRID = 1 << 21          # cap on the CCF grid (the resolution is coarsened above it)
LEVELS = (0.9, 0.75, 0.5, 0.25)


def _split_ccf(t, start, stop, core, nbin, res, n_split, rng):
    grid = uniform_grid(start, stop, res)
    cs = []
    peaks = []
    for _ in range(n_split):
        m = rng.random(t.size) < 0.5
        a, b = t[m], t[~m]
        if a.size < 2 or b.size < 2:
            continue
        ca = sample_curve(*adaptive_lightcurve(a, nbin, start, stop, *core), grid)
        cb = sample_curve(*adaptive_lightcurve(b, nbin, start, stop, *core), grid)
        lags, c = ccf(ca, cb, res, "classic")
        cs.append(c)
        sel = np.abs(lags) <= (core[1] - core[0])
        peaks.append(lags[sel][np.argmax(c[sel])])
    if not cs:
        return None, None, np.array([])
    return lags, np.mean(cs, 0), np.asarray(peaks)


def _half_widths(lags, c, max_lag):
    """Half-widths at which the normalised CCF falls below each level (both sides averaged)."""
    sel = np.abs(lags) <= max_lag
    x, y = lags[sel], c[sel]
    i0 = int(np.argmin(np.abs(x)))
    edge = np.median(y[np.abs(x) >= 0.8 * max_lag]) if np.any(np.abs(x) >= 0.8 * max_lag) else y.min()
    top = y[i0]
    if top <= edge:
        return [np.nan] * len(LEVELS), np.nan
    yn = (y - edge) / (top - edge)
    out = []
    for lev in LEVELS:
        w = []
        right = np.flatnonzero(yn[i0:] < lev)
        left = np.flatnonzero(yn[:i0 + 1][::-1] < lev)
        if right.size:
            w.append(x[i0 + right[0]] - x[i0])
        if left.size:
            w.append(x[i0] - x[i0 - left[0]])
        out.append(float(np.mean(w)) if w else max_lag)
    return out, float(top - edge)


def burst_features(t, start, stop, core_start, core_stop, nbin, res, n_split=8, seed=0):
    """
    t: photon times relative to t0 (s); [start, stop] curve window; [core_start,
    core_stop] T90; nbin, res: N photons per bin and CCF grid step used for the CCF
    features. Returns a dict of features (times in s, also scaled by T90).
    """
    rng = np.random.default_rng(seed)
    t = np.sort(np.asarray(t, float))
    t = t[(t >= start) & (t <= stop)]
    t90 = core_stop - core_start
    core = (core_start, core_stop)
    n_core = int(np.sum((t >= core_start) & (t <= core_stop)))
    out_len = (stop - start) - t90
    n_out = t.size - n_core
    bkg = n_out / out_len if out_len > 0 else np.nan
    src = n_core - (bkg * t90 if np.isfinite(bkg) else 0.0)
    f = dict(t90=t90, log_t90=np.log10(t90), n_win=t.size, n_core=n_core,
             log_n_core=np.log10(max(n_core, 1)), rate_core=n_core / t90,
             log_rate_core=np.log10(max(n_core, 1) / t90),
             bkg_rate=bkg, log_bkg_rate=np.log10(bkg) if bkg and bkg > 0 else np.nan,
             snr=src / np.sqrt(max(n_core, 1)), src_frac=src / max(n_core, 1),
             pad_factor=(core_start - start) / t90, nbin=nbin, res=res,
             log_nbin=np.log10(nbin), log_res=np.log10(res))
    # variability of the full curve at a few N
    for nb in (10, 50, 200):
        if t.size > 3 * nb:
            tt, rr = adaptive_lightcurve(t, nb, start, stop, *core)
            tv = minimal_time_scale(tt, rr, nb)
            f[f"log_tvar_n{nb}"] = np.log10(tv) if tv > 0 else np.nan
            f[f"log_tvar_n{nb}_t90"] = np.log10(tv / t90) if tv > 0 else np.nan
        else:
            f[f"log_tvar_n{nb}"] = f[f"log_tvar_n{nb}_t90"] = np.nan
    # mean CCF of disjoint halves at (nbin, res)
    eff_res = max(res, (stop - start) / MAX_GRID)
    f["eff_res"] = eff_res
    lags, c, peaks = _split_ccf(t, start, stop, core, nbin, eff_res, n_split, rng)
    if lags is None:
        return f
    hw, depth = _half_widths(lags, c, t90)
    for lev, w in zip(LEVELS, hw):
        f[f"log_hw{int(lev * 100)}"] = np.log10(w) if w and w > 0 else np.nan
        f[f"log_hw{int(lev * 100)}_t90"] = np.log10(w / t90) if w and w > 0 else np.nan
    f["ccf_depth"] = depth
    f["peak_spread"] = float(np.std(peaks)) if peaks.size > 1 else np.nan
    f["log_peak_spread"] = np.log10(f["peak_spread"]) if f["peak_spread"] and f["peak_spread"] > 0 else np.nan
    # sharpness of the top: drop of the CCF within a few grid steps
    i0 = int(np.argmin(np.abs(lags)))
    for k in (1, 5, 20):
        if i0 + k < c.size:
            f[f"drop_{k}"] = float(c[i0] - 0.5 * (c[i0 + k] + c[i0 - k]))
    # current ML recognition of the main peak (as additional information)
    try:
        from .peakml import find_main_peak
        ml = find_main_peak(lags, c, eff_res, t90, peak_hint=0.0)
        f["log_ml_sigma"] = np.log10(ml["sigma"]) if ml["sigma"] > 0 else np.nan
        f["log_ml_width"] = np.log10(ml["width"]) if ml["width"] > 0 else np.nan
        f["ml_k"] = ml["k"]
    except Exception:
        f["log_ml_sigma"] = f["log_ml_width"] = f["ml_k"] = np.nan
    return f
