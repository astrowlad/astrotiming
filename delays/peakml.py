"""
Machine-learning identification of the main CCF peak.

1. Gaussian smoothing of the CCF. The scale is chosen automatically: the
   smallest one (among res * 1, 2, 4, ...) for which the number of significant
   local maxima stops changing when the scale is doubled; or it is given by
   the user (--ccf-smooth, in seconds).
2. The broad envelope (the same smoothed CCF smoothed again on a scale
   ~ max_lag/5) is subtracted from the smoothed CCF: in the "classic" CCF the
   burst envelope carries much more mass than the narrow peak and would
   otherwise dominate. A Gaussian Mixture Model (EM) is fitted to the remaining
   excess, treated as a density in tau. The number of components (1..kmax) is
   chosen with the BIC, counting intervals as long as the smoothing scale as
   independent samples.
3. Main peak = the tallest component (weight / sigma) among those containing
   (within 2 sigma) the median of the pilot-run maxima: the maxima tell WHERE
   the peak is, the GMM how WIDE it is. Without pilot runs: the tallest one.
   Proposed fit window: component centre ± the distance to the first local
   minimum of the smoothed CCF (where the peak separates from the side lobes),
   limited to between 2 and 4 sigma of the component.

The smoothing is used only to identify the peak: the fit of the lag and of
sigma_CCF is then performed on the unsmoothed CCF, as in the original method.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


MAX_POINTS = 20000          # CCF samples used for the identification


def smooth_ccf(lags, c, scale):
    res = float(lags[1] - lags[0])
    return gaussian_filter1d(np.asarray(c, float), max(scale / res, 0.5), mode="nearest")


def _n_peaks(y):
    if np.std(y) == 0:
        return 0
    pk, _ = find_peaks(y, prominence=0.5 * np.std(y))
    return pk.size


def auto_smoothing(lags, c, res, max_scale):
    """Smallest scale for which the number of significant peaks is stable."""
    scales = []
    s = res
    while s <= max_scale:
        scales.append(s)
        s *= 2
    if len(scales) < 2:
        return res
    counts = [_n_peaks(smooth_ccf(lags, c, s)) for s in scales]
    for i in range(len(scales) - 1):
        if counts[i] == counts[i + 1] and counts[i] >= 1:
            return scales[i]
    return scales[-1]


def _wgmm(x, p, k, n_eff, n_iter=300, tol=1e-9, init_mu=None):
    """Weighted 1D GMM (EM). x: positions, p: normalised weights (sum 1)."""
    span = x[-1] - x[0]
    mu = np.array(init_mu[:k], float) if init_mu is not None and len(init_mu) >= k else \
        np.quantile(np.repeat(x, 1), (np.arange(k) + 0.5) / k)
    var = np.full(k, (span / (4 * k)) ** 2)
    w = np.full(k, 1.0 / k)
    floor = (span * 1e-4) ** 2
    ll_old = -np.inf
    for _ in range(n_iter):
        logp = -0.5 * (x[:, None] - mu) ** 2 / var - 0.5 * np.log(2 * np.pi * var) + np.log(w)
        m = logp.max(1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(logp - m).sum(1))
        r = np.exp(logp - lse[:, None])
        ll = float(np.sum(p * lse))
        nk = (p[:, None] * r).sum(0) + 1e-15
        w = nk / nk.sum()
        mu = (p[:, None] * r * x[:, None]).sum(0) / nk
        var = np.maximum((p[:, None] * r * (x[:, None] - mu) ** 2).sum(0) / nk, floor)
        if abs(ll - ll_old) < tol * max(1.0, abs(ll)):
            break
        ll_old = ll
    bic = -2 * n_eff * ll + (3 * k - 1) * np.log(n_eff)
    return dict(k=k, w=w, mu=mu, sigma=np.sqrt(var), bic=bic)


def find_main_peak(lags, c, res, max_lag, smooth=None, kmax=5, center_hint=0.0, peak_hint=None):
    """
    Identify the main CCF peak.

    Returns dict: center, width (= 2 sigma of the component), sigma, smooth,
    k (number of components chosen by the BIC), components
    [(mu, sigma, weight, height)], ys (smoothed CCF, for plotting).
    Raises RuntimeError if nothing is found.
    """
    lags = np.asarray(lags, float)
    c = np.asarray(c, float)
    sel = np.abs(lags - center_hint) <= max_lag
    x, y = lags[sel], c[sel]
    if x.size < 10 or not np.all(np.isfinite(y)):
        raise RuntimeError("CCF too short for peak identification")
    if x.size > MAX_POINTS:
        # identification only: block-average the CCF to <= MAX_POINTS samples
        # (smoothing with kernels of 10^5 samples would take hours on fine grids)
        f = int(np.ceil(x.size / MAX_POINTS))
        n = (x.size // f) * f
        x = x[:n].reshape(-1, f).mean(1)
        y = y[:n].reshape(-1, f).mean(1)
        res = res * f
    scale = smooth if smooth else auto_smoothing(x, y, res, max(max_lag / 8, 4 * res))
    ys = smooth_ccf(x, y, scale)
    env_scale = max(max_lag / 5.0, 20 * scale)
    envelope = smooth_ccf(x, ys, env_scale)
    base = float(np.median(envelope))
    exc = np.clip(ys - envelope, 0.0, None)
    keep = exc > 0.02 * exc.max() if exc.max() > 0 else np.zeros(exc.size, bool)
    if keep.sum() < 5:
        raise RuntimeError("No significant excess in the CCF")
    xx, pp = x[keep], exc[keep] / exc[keep].sum()
    n_eff = max((xx[-1] - xx[0]) / max(scale, res), 2.0)
    pk, prop = find_peaks(ys, prominence=0.0)
    order = np.argsort(prop["prominences"])[::-1] if pk.size else []
    init = [x[pk[i]] for i in order]
    fits = []
    for k in range(1, kmax + 1):
        if k > max(1, len(init)) + 1:
            break
        fits.append(_wgmm(xx, pp, k, n_eff, init_mu=init if len(init) >= k else None))
    best = min(fits, key=lambda f: f["bic"])
    height = best["w"] / best["sigma"]
    j = int(np.argmax(height))
    if peak_hint is not None and np.isfinite(peak_hint):
        cont = np.abs(best["mu"] - peak_hint) <= 2 * best["sigma"]
        if cont.any():
            j = int(np.flatnonzero(cont)[np.argmax(height[cont])])
    comps = sorted(zip(best["mu"], best["sigma"], best["w"], height), key=lambda t: -t[3])
    mu_j, sg_j = float(best["mu"][j]), float(best["sigma"][j])
    # width from the smoothed (non-detrended) CCF: up to the first local
    # minimum on each side, where the peak separates from the lobes; 2 to 4 sigma
    yw = smooth_ccf(x, ys, max(sg_j / 2, scale))   # minima searched at the peak scale
    ic = int(np.argmin(np.abs(x - mu_j)))
    il = ic
    while il > 0 and yw[il - 1] <= yw[il]:
        il -= 1
    ir = ic
    while ir < yw.size - 1 and yw[ir + 1] <= yw[ir]:
        ir += 1
    half = min(mu_j - x[il], x[ir] - mu_j)
    half = float(np.clip(half, 2 * sg_j, 4 * sg_j))
    return dict(center=mu_j, sigma=sg_j,
                width=float(min(max(half, 3 * res), max_lag)),
                smooth=float(scale), k=int(best["k"]), components=comps,
                x=x, ys=ys, envelope=envelope, baseline=base)
