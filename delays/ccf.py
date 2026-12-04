"""
Cross-correlation and lag estimation.

Sign convention (same as the original script, cf. `explain_delay`):
    lag > 0  =>  series A (first band) LAGS behind B
                 (B arrives first, "B leads A").

Two estimators:
* "classic": the original one. Circular CCF via FFT of the NON
  mean-subtracted curves, |CCF| normalised to its maximum. Intended for curves
  that start and end at the background level (T before and T after), so the
  circular effect is harmless.
* "pearson": mean-subtracted curves, zero-padding (no wrap-around),
  normalisation to the Pearson coefficient. This is the correct estimator for
  persistent sources (GTI segments, with or without background before/after):
  the circular CCF would mix the end of the segment with its start, and without
  subtracting the mean the constant component gives a triangular baseline
  centred at lag 0 that pulls the fit towards zero when the relative
  variability is small.
"""

import warnings

import numpy as np
import scipy.optimize
from scipy.stats import sigmaclip


def ccf(x, y, res, method="classic"):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = x.size
    if method == "classic":
        c = np.fft.ifft(np.fft.fft(x) * np.conj(np.fft.fft(y)))
        c = np.abs(np.fft.fftshift(c))
        lags = (np.arange(n) - n // 2) * res
        m = c.max()
        return lags, (c / m if m > 0 else c)
    if method == "pearson":
        xm, ym = x - x.mean(), y - y.mean()
        nfft = 1 << int(np.ceil(np.log2(2 * n)))
        c = np.fft.irfft(np.fft.rfft(xm, nfft) * np.conj(np.fft.rfft(ym, nfft)), nfft)
        c = np.concatenate([c[-(n - 1):], c[:n]])
        norm = np.sqrt(np.sum(xm ** 2) * np.sum(ym ** 2))
        lags = np.arange(-(n - 1), n) * res
        return lags, (c / norm if norm > 0 else c)
    raise ValueError(f"Unknown CCF method: {method}")


def gaussian(x, amplitude, mean, sigma, offset):
    return np.abs(amplitude) * np.exp(-((x - mean) ** 2) / (2 * sigma ** 2)) + offset


def peak_lag(lags, c, max_lag=None):
    m = np.ones(lags.size, bool) if max_lag is None else np.abs(lags) <= max_lag
    if not m.any():
        m[:] = True
    i = np.flatnonzero(m)[np.argmax(c[m])]
    return float(lags[i])


def sigma_resolved(sig, res, width):
    """
    A Gaussian width is measurable only between one grid step and the fit
    half-width: narrower than one step it is a single point, wider than the
    window it is unconstrained (only the top of the peak is inside).
    """
    return bool(np.isfinite(sig) and res <= sig <= width)


def fit_lag(lags, c, center, width, res, method="fit", full=False):
    """
    Lag estimate from the CCF.

    method="fit":     Gaussian + offset in [center-width, center+width]
                      (as `global_correlation` in "manual" mode).
    method="maximum": lag of the absolute maximum within the window.

    Returns (lag, sigma_ccf), or (nan, nan) if the fit fails; with full=True
    also the fitted parameters (amplitude, mean, sigma, offset) or None.
    """
    bad = (np.nan, np.nan, None) if full else (np.nan, np.nan)
    if not np.all(np.isfinite(c)) or np.allclose(c, c[0], rtol=1e-10, atol=1e-12):
        return bad
    width = max(width, 3 * res)
    sel = (lags >= center - width) & (lags <= center + width)
    if sel.sum() < 5:
        k = np.argmin(np.abs(lags - center))
        sel = np.zeros(lags.size, bool)
        sel[max(0, k - 3): k + 4] = True
    x, y = lags[sel], c[sel]
    imax = np.argmax(y)
    if method == "maximum":
        return (float(x[imax]), np.nan, None) if full else (float(x[imax]), np.nan)
    guess = [y.max() - y.min(), x[imax], max(np.std(x), res), y.min()]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", scipy.optimize.OptimizeWarning)
            p, _ = scipy.optimize.curve_fit(gaussian, x, y, p0=guess, maxfev=5000)
    except (RuntimeError, ValueError):
        return bad
    mu, sig = float(p[1]), abs(float(p[2]))
    # degenerate fit: centre outside the window -> discarded (like the original 999s)
    if not (x[0] - res <= mu <= x[-1] + res) or not np.isfinite(mu):
        return bad
    return (mu, sig, p) if full else (mu, sig)


def sigma_window(lags, c, center, width0, k, res, max_lag=None, n_grid=80, tol=0.01, scales=None,
                 min_sigma=0.0, max_sigma=None):
    """
    Half-width of the fit window used for sigma_CCF: k times the sigma of the Gaussian
    fitted to the reference CCF c (mean of the split/simulated CCFs, or the data CCF),
    centred on `center`, self-consistent: sigma = fit of c in [center - k sigma, center + k sigma].

    The self-consistent widths are searched on a log grid of trial sigmas from 2 res to
    max_lag / k: g(s) = fit(k s) - s changes sign from + to - at every stable solution,
    refined by bisection. A CCF can have more than one (e.g. a narrow spike on a broad
    pulse): the NARROWEST is used (the fastest variability scale); all of them are appended
    to the list `scales` if given. Widths below min_sigma (the mean bin duration: narrower
    structures are not resolved by the light curves) are not searched. width0 is not used.
    Returns (half_width, sigma_reference) or (nan, nan) if there is none.
    """
    lim = max_lag if max_lag is not None and np.isfinite(max_lag) else float(lags[-1] - lags[0]) / 2

    def g(s):
        v = fit_lag(lags, c, center, min(k * s, lim), res)[1]
        return v - s if np.isfinite(v) else np.nan

    lo, hi = max(2 * res, min_sigma), lim / k
    if max_sigma is not None:
        hi = min(hi, max_sigma)
    if not hi > lo:
        return np.nan, np.nan
    grid = np.geomspace(lo, hi, n_grid)
    gv = np.array([g(s) for s in grid])
    roots = []
    for i in range(n_grid - 1):
        a, b, ga, gb = grid[i], grid[i + 1], gv[i], gv[i + 1]
        if not (np.isfinite(ga) and np.isfinite(gb)) or not (ga > 0 >= gb):
            continue
        for _ in range(40):
            m = np.sqrt(a * b)
            gm = g(m)
            if not np.isfinite(gm):
                break
            if gm > 0:
                a = m
            else:
                b = m
            if b - a <= tol * m:
                break
        roots.append(float(np.sqrt(a * b)))
    if scales is not None:
        scales.extend(roots)
    if not roots:
        return np.nan, np.nan
    sig = roots[0]
    return float(min(k * sig, lim)), float(sig)


def fit_window_from_peaks(peak_lags, res):
    """
    Centre and width of the fit window from the distribution of CCF maxima
    (as `finding_best_fw`: centre = mean, width = 2 sigma), with sigma-clipping
    for robustness against spurious peaks.
    """
    p = np.asarray(peak_lags, float)
    p = p[np.isfinite(p)]
    if p.size < 2:
        raise RuntimeError("Too few valid CCF maxima to define the fit window")
    clipped = sigmaclip(p, 3.0, 3.0).clipped if p.size > 5 else p
    if clipped.size < 2:
        clipped = p
    center = float(np.mean(clipped))
    width = 2.0 * float(np.std(clipped))
    return center, max(width, 3 * res)

