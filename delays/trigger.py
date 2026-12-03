"""Burst trigger and window finder on adaptive (N-photon) light curves.

Statistics of Leone et al. 2025, A&A (arXiv:2506.04014), Sect. 2.2 and
Appendices A-C: rate r_i = N / dt_i with the equal-density Poisson interval
[eps-(N,k) r_i, eps+(N,k) r_i] at k sigma. A rate point is a significant excess
when eps-(N,k) r_i is above the background averaged over its bin; the
significant points are histogrammed in time and the histogram bins that are
not compatible with the false-alarm rate give the burst window(s).
Command line: run_trigger.py.

dt definition: "contiguous" (default) bin i = [t_iN, t_(i+1)N), N photons and
N waiting times, likelihood r^N exp(-r dt) = Q_{N,dt}(r) of Eq. 19; "paper"
dt = t_(iN+N-1) - t_iN (Eq. 6), N-1 waiting times.
"""

import os

import numpy as np
from numpy.polynomial import Polynomial
from scipy.optimize import brentq, minimize
from scipy.special import erfc, gammainc, gammaincc, lambertw
from scipy.stats import binom

# --------------------------------------------------------------------------
# Poisson confidence intervals (Appendix C)
# --------------------------------------------------------------------------

_EPS_CACHE = {}
_TABLES = {}


def _eps_exact(N, nsigma):
    """Relative equal-density interval [eps-, eps+] of the rate for N counts.

    In units u = r dt / N the density is Gamma(N+1); we look for
    u_min < 1 < u_max with equal density (ln u - u equal) and
    P(u_min < u < u_max) = CL = erf(k / sqrt 2).
    """
    alpha = erfc(nsigma / np.sqrt(2.0))  # 1 - CL, precise also at 5 sigma

    def umax(umin):
        c = np.log(umin) - umin  # <= -1
        if c >= -1.0 - 1e-15:
            return 1.0
        if c > -1.0 - 1e-6:  # near the mode: Lambert W is ill-conditioned
            return brentq(lambda u: np.log(u) - u - c, 1.0, 2.0 - umin + 1e-3,
                          xtol=1e-15)
        return float(np.real(-lambertw(-np.exp(c), -1)))

    def g(lu):
        u = np.exp(lu)
        return gammainc(N + 1, N * u) + gammaincc(N + 1, N * umax(u)) - alpha

    lo = -1.0
    while g(lo) > 0:  # widen bracket for very high sigma / small N
        lo *= 2
    hi = -1e-9
    while g(hi) < 0:  # very large N: interval very narrow
        hi /= 10
    lu = brentq(g, lo, hi, xtol=1e-14, rtol=1e-13)
    u = np.exp(lu)
    return u, umax(u)


def load_tables(table_dir):
    """Load the gmin_gmax(Ksigma).txt tables (columns: N eps- eps+)."""
    for k in range(1, 10):
        p = os.path.join(table_dir, f"gmin_gmax({k}sigma).txt")
        if os.path.exists(p):
            d = np.loadtxt(p)
            _TABLES[k] = {int(n): (a, b) for n, a, b in d}


def eps_interval(N, nsigma):
    key = (int(N), float(nsigma))
    if key not in _EPS_CACHE:
        k = float(nsigma)
        tab = _TABLES.get(int(k)) if k.is_integer() else None
        if tab is not None and int(N) in tab:
            _EPS_CACHE[key] = tab[int(N)]
        else:
            _EPS_CACHE[key] = _eps_exact(int(N), k)
    return _EPS_CACHE[key]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def parse_intervals(s):
    if not s:
        return None
    out = []
    for chunk in s.split(","):
        a, b = chunk.split(":")
        out.append((float(a), float(b)))
    return out


# --------------------------------------------------------------------------
# Adaptive light curve
# --------------------------------------------------------------------------

def adaptive_lc(t, N, dt_def="contiguous"):
    nb = (t.size - 1) // N
    idx = np.arange(nb) * N
    start = t[idx]
    stop = t[idx + N] if dt_def == "contiguous" else t[idx + N - 1]
    dt = np.maximum(stop - start, 1e-9)
    tc = t[: nb * N].reshape(nb, N).mean(axis=1)  # Eq. 8 barycentre
    rate = N / dt
    return dict(start=start, stop=stop, dt=dt, tc=tc, rate=rate, N=N)


def p_false_alarm(N, eps_lo, dt_def="contiguous"):
    """P(eps- * r > B) when only background (rate B) is present.

    contiguous: dt ~ Gamma(N, B)  -> P(dt < N eps-/B) = P(N, N eps-)
    paper:      dt ~ Gamma(N-1, B)
    """
    a = N if dt_def == "contiguous" else max(N - 1, 1)
    return float(gammainc(a, N * eps_lo))


# --------------------------------------------------------------------------
# Background
# --------------------------------------------------------------------------

class PolyBkg:
    def __init__(self, coef, t0, ts, deg):
        self.p = Polynomial(coef)
        self.P = self.p.integ()
        self.t0, self.ts, self.deg = t0, ts, deg

    def rate(self, t):
        return self.p((np.asarray(t) - self.t0) / self.ts)

    def mean_over(self, a, b):
        xa = (a - self.t0) / self.ts
        xb = (b - self.t0) / self.ts
        return (self.P(xb) - self.P(xa)) * self.ts / np.maximum(b - a, 1e-12)


def _intervals_overlap(a, b, ivs):
    bad = np.zeros(np.size(a), bool)
    for lo, hi in ivs:
        bad |= (b > lo) & (a < hi)
    return bad


def _fine_bins(t, gti, bw):
    edges = np.arange(gti[0, 0], gti[-1, 1] + bw, bw)
    c, _ = np.histogram(t, edges)
    a, b = edges[:-1], edges[1:]
    inside = np.zeros(a.size, bool)
    for g0, g1 in gti:
        inside |= (a >= g0) & (b <= g1)
    return a[inside], b[inside], c[inside].astype(float)


def _fit_poly_mle(x, c, expo, deg):
    # weighted LS start
    r = c / expo
    w = np.sqrt(np.maximum(c, 1.0)) / expo
    coef0 = np.polynomial.polynomial.polyfit(x, r, deg, w=w)
    V = np.vander(x, deg + 1, increasing=True)

    def nll(cf):
        mu = (V @ cf) * expo
        if np.any(mu <= 0):
            return 1e30, np.zeros_like(cf)
        f = np.sum(mu - c * np.log(mu))
        grad = V.T @ ((1 - c / mu) * expo)
        return f, grad

    res = minimize(nll, coef0, jac=True, method="L-BFGS-B")
    cf = res.x if res.success or res.fun < nll(coef0)[0] else coef0
    mu = (V @ cf) * expo
    # deviance (Poisson), used for BIC
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(c > 0, c * np.log(c / mu), 0.0)
    dev = 2 * np.sum(term - (c - mu))
    return cf, dev


def fit_background(t, gti, bw, exclude=None, include=None, deg=None, maxdeg=4):
    a, b, c = _fine_bins(t, gti, bw)
    ok = np.ones(a.size, bool)
    if include:
        ok &= np.any([(a >= lo) & (b <= hi) for lo, hi in include], axis=0)
    if exclude:
        ok &= ~_intervals_overlap(a, b, exclude)
    if ok.sum() < 5:
        raise RuntimeError("Too few background bins to fit the background")
    tm = 0.5 * (a + b)
    t0 = 0.5 * (gti[0, 0] + gti[-1, 1])
    ts = 0.5 * (gti[-1, 1] - gti[0, 0])
    x, cc, ex = (tm[ok] - t0) / ts, c[ok], (b - a)[ok]
    degs = [deg] if deg is not None else range(0, maxdeg + 1)
    best = None
    for d in degs:
        cf, dev = _fit_poly_mle(x, cc, ex, d)
        bic = dev + (d + 1) * np.log(cc.size)
        if best is None or bic < best[0]:
            best = (bic, cf, d)
    bkg = PolyBkg(best[1], t0, ts, best[2])
    bkg.fit_bins = (a, b, c, ok)
    return bkg


def auto_source_mask(t, gti, bw, clip=3.0, dilate=3, maxiter=15, deg=None):
    """Iterative clipping of fine bins above the background (initial guess)."""
    a, b, c = _fine_bins(t, gti, bw)
    med = np.median(c)
    bad = c > med + clip * np.sqrt(max(med, 1.0))
    for _ in range(maxiter):
        bad_d = _dilate(bad, dilate)
        ivs = _mask_to_intervals(a, b, bad_d)
        bkg = fit_background(t, gti, bw, exclude=ivs, deg=deg)
        mu = bkg.mean_over(a, b) * (b - a)
        new_bad = (c - mu) > clip * np.sqrt(np.maximum(mu, 1.0))
        new_bad &= _dilate(new_bad, 1) & _neighbours(new_bad)  # need >=2 adjacent
        if np.array_equal(new_bad, bad):
            break
        bad = new_bad
    return _mask_to_intervals(a, b, _dilate(bad, dilate)), bkg


def _neighbours(m):
    """True where m and at least one adjacent element is also True."""
    left = np.r_[False, m[:-1]]
    right = np.r_[m[1:], False]
    return m & (left | right)


def _dilate(m, n):
    out = m.copy()
    for k in range(1, n + 1):
        out[k:] |= m[:-k]
        out[:-k] |= m[k:]
    return out


def _mask_to_intervals(a, b, m):
    ivs = []
    i = 0
    while i < m.size:
        if m[i]:
            j = i
            while j + 1 < m.size and m[j + 1]:
                j += 1
            ivs.append((a[i], b[j]))
            i = j + 1
        else:
            i += 1
    return ivs


# --------------------------------------------------------------------------
# Trigger
# --------------------------------------------------------------------------

def flag_points(lc, bkg, nsigma, dt_def):
    N = lc["N"]
    em, ep = eps_interval(N, nsigma)
    B = bkg.mean_over(lc["start"], lc["stop"])
    lc["bkg"] = B
    lc["rlo"] = em * lc["rate"]
    lc["rhi"] = ep * lc["rate"]
    lc["excess"] = lc["rlo"] > B
    lc["deficit"] = lc["rhi"] < B
    lc["eps"] = (em, ep)
    lc["p_fa"] = p_false_alarm(N, em, dt_def)
    return lc


def excess_photons(lc):
    s = lc["excess"]
    return float(np.sum(lc["N"] - lc["bkg"][s] * lc["dt"][s]))


def empirical_fa(lc, windows):
    """Fraction of significant points outside the burst windows."""
    out = np.ones(lc["tc"].size, bool)
    for w in windows:
        out &= ~((lc["tc"] >= w["tstart"]) & (lc["tc"] <= w["tstop"]))
    return float(lc["excess"][out].mean()) if out.any() else np.nan


def significance_histogram(lc, gti, width, far, p=None):
    """p: false-alarm probability per point (default: exact Poisson value)."""
    edges = np.arange(gti[0, 0], gti[-1, 1] + width, width)
    n_all, _ = np.histogram(lc["tc"], edges)
    n_sig, _ = np.histogram(lc["tc"][lc["excess"]], edges)
    p = lc["p_fa"] if p is None else p
    nbins = max(int(np.sum(n_all > 0)), 1)
    p_bin = far / nbins  # trials correction over the histogram bins
    # threshold: smallest m with P(X >= m | Binom(n_all, p)) <= p_bin
    thr = np.full(n_all.size, np.inf)
    for i, n in enumerate(n_all):
        if n == 0:
            continue
        m = int(binom.isf(p_bin, n, p)) + 1
        thr[i] = max(m, 1)
    on = n_sig >= thr
    return dict(edges=edges, n_all=n_all, n_sig=n_sig, thr=thr, on=on,
                p_bin=p_bin, p_point=p)


def find_windows(lc, hist, merge_gap):
    e = hist["edges"]
    ivs = _mask_to_intervals(e[:-1], e[1:], hist["on"])
    merged = []
    for lo, hi in ivs:
        if merged and lo - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], hi)
        else:
            merged.append((lo, hi))
    out = []
    for lo, hi in merged:
        s = lc["excess"] & (lc["tc"] >= lo) & (lc["tc"] < hi)
        if not np.any(s):
            continue
        t1 = lc["start"][s].min()
        t2 = lc["stop"][s].max()
        allp = (lc["tc"] >= t1) & (lc["tc"] <= t2)
        excess = np.sum(lc["N"] - lc["bkg"][allp] * lc["dt"][allp])
        out.append(dict(tstart=t1, tstop=t2, duration=t2 - t1,
                        n_sig=int(s.sum()), excess=float(excess)))
    return out


# --------------------------------------------------------------------------
# Optimal N
# --------------------------------------------------------------------------

def noise_excess(lc, dt_def="contiguous"):
    """Mean and standard deviation of excess_photons(lc) when only background is present.

    With x = B dt ~ Gamma(a) (a = N contiguous, N-1 paper), a point is flagged when
    x < c = N eps-, and adds N - x photons: E[(N-x) 1{x<c}] = N P(a,c) - a P(a+1,c),
    E[(N-x)^2 1{x<c}] = N^2 P(a,c) - 2 N a P(a+1,c) + a(a+1) P(a+2,c); the n points
    are independent (gammainc = regularized lower P)."""
    N = lc["N"]
    a = N if dt_def == "contiguous" else max(N - 1, 1)
    c = N * lc["eps"][0]
    P0, P1, P2 = gammainc(a, c), gammainc(a + 1, c), gammainc(a + 2, c)
    m1 = N * P0 - a * P1
    m2 = N * N * P0 - 2 * N * a * P1 + a * (a + 1) * P2
    n = lc["tc"].size
    return n * m1, np.sqrt(max(n * (m2 - m1 * m1), 0.0))


def detection_score(lc, gti, width):
    """Trial-corrected significance of the most significant histogram bin:
    -log10(nbins * min_i P(X >= n_sig_i | Binom(n_all_i, p_FA))); > -log10(far) = detection."""
    edges = np.arange(gti[0, 0], gti[-1, 1] + width, width)
    n_all, _ = np.histogram(lc["tc"], edges)
    n_sig, _ = np.histogram(lc["tc"][lc["excess"]], edges)
    on = (n_all > 0) & (n_sig > 0)
    nbins = max(int(np.sum(n_all > 0)), 1)
    if not on.any():
        return 0.0
    logp = binom.logsf(n_sig[on] - 1, n_all[on], lc["p_fa"]).min() / np.log(10)
    return float(max(-(logp + np.log10(nbins)), 0.0))


def scan_N(t, bkg, nsigma, dt_def, grid, frac, gti=None, hist_bin=None, far=1e-3):
    """Optimal N, among the N with which the burst is detected (detection_score >
    -log10 far, the histogram step that gives the windows): smallest N whose net excess
    photons (excess of the significant points minus the mean expected from background-
    only false alarms, noise_excess) is >= frac of the maximum. Without the detection
    condition, for faint short bursts the excess is dominated by the false alarms of
    the whole light curve and the scan ends on the smallest N.
    No N detects the burst: the N with the highest score.
    Columns: N, net excess, n_sig, dt_1%, dt_med, eps-, p_FA, noise mean, noise sd, score."""
    if gti is None:
        gti = np.array([[t[0], t[-1]]])
    rows = []
    for N in grid:
        if (t.size - 1) // N < 50:
            continue
        lc = flag_points(adaptive_lc(t, N, dt_def), bkg, nsigma, dt_def)
        mu, sd = noise_excess(lc, dt_def)
        S = excess_photons(lc) - mu
        dt_min = np.percentile(lc["dt"], 1)  # ~ best time resolution (peak)
        dt_bkg = np.median(lc["dt"])
        score = detection_score(lc, gti, hist_bin or 10 * dt_bkg)
        rows.append((N, S, int(lc["excess"].sum()), dt_min, dt_bkg,
                     lc["eps"][0], lc["p_fa"], mu, sd, score))
    rows = np.array(rows)
    if rows[:, 9].max() <= 0:
        return rows, None
    det = rows[:, 9] > -np.log10(far)          # N with which the burst is detected
    if not det.any():                         # none: the most significant N
        return rows, int(rows[np.argmax(rows[:, 9]), 0])
    smax = rows[det, 1].max()
    if smax <= 0:
        return rows, int(rows[det, 0][np.argmax(rows[det, 9])])
    Nopt = int(rows[det & (rows[:, 1] >= frac * smax), 0].min())
    return rows, Nopt


# --------------------------------------------------------------------------
# Plot
# --------------------------------------------------------------------------

def make_plot(lc, bkg, hist, windows, scan, Nopt, args, meta, out_png):
    """args needs: sigma, show, nopt_frac, far, hist_bin_used."""
    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(13, 11))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.3, 1.3, 1], hspace=0.35,
                          wspace=0.22)
    ax1 = fig.add_subplot(gs[0, :])
    ax2 = fig.add_subplot(gs[1, :])
    ax3 = fig.add_subplot(gs[2, 0])
    ax4 = fig.add_subplot(gs[2, 1])

    N, k = lc["N"], args.sigma
    tc, r = lc["tc"], lc["rate"]
    tt = np.linspace(tc[0], tc[-1], 2000)
    lab_t = "Time since trigger (s)" if meta["has_trig"] else "Time (s)"

    for ax, zoom in ((ax1, False), (ax2, True)):
        if zoom and windows:
            w0 = min(w["tstart"] for w in windows)
            w1 = max(w["tstop"] for w in windows)
            pad = max(0.3 * (w1 - w0), 5 * np.median(lc["dt"]))
            sel = (tc > w0 - pad) & (tc < w1 + pad)
        else:
            sel = np.ones(tc.size, bool)
        ax.fill_between(tc[sel], lc["rlo"][sel], lc["rhi"][sel], step=None,
                        color="tab:blue", alpha=0.25, lw=0,
                        label=fr"{k:g}$\sigma$ interval")
        ax.plot(tc[sel], r[sel], color="tab:blue", lw=0.6,
                label=f"adaptive LC, N={N}")
        s = sel & lc["excess"]
        ax.plot(tc[s], r[s], ".", color="tab:red", ms=3,
                label=fr"excess > {k:g}$\sigma$ ({int(lc['excess'].sum())})")
        tsel = tt[(tt >= tc[sel][0]) & (tt <= tc[sel][-1])]
        ax.plot(tsel, bkg.rate(tsel), color="k", lw=1.3,
                label=f"background (poly deg {bkg.deg})")
        for i, w in enumerate(windows):
            ax.axvspan(w["tstart"], w["tstop"], color="orange", alpha=0.18,
                       label="burst window" if i == 0 else None)
        ax.set_ylabel("Rate (c/s)")
        ax.set_xlabel(lab_t)
        if zoom:
            ax.set_xlim(tc[sel][0], tc[sel][-1])
    ax1.legend(loc="upper right", fontsize=8)
    ax1.set_title(f"{meta['object']} {meta['detector']}  [{meta['energy']}]")
    ax2.set_title("zoom on the burst window")

    e = hist["edges"]
    ax3.stairs(hist["n_sig"], e, fill=True, color="tab:red", alpha=0.6,
               label="significant points")
    thr = np.where(np.isfinite(hist["thr"]), hist["thr"], np.nan)
    ax3.stairs(thr, e, color="k", lw=0.8, label="FA threshold")
    for w in windows:
        ax3.axvspan(w["tstart"], w["tstop"], color="orange", alpha=0.18)
    ax3.set_xlabel(lab_t)
    ax3.set_ylabel(f"# points > {k:g}σ / {args.hist_bin_used:.3g} s")
    ax3.legend(fontsize=8)

    if scan is not None and len(scan):
        ax4.plot(scan[:, 0], scan[:, 1], "o-", color="tab:green", label="net excess photons")
        det = scan[:, 9] > -np.log10(args.far)
        ax4.plot(scan[det, 0], scan[det, 1], "o", mfc="none", mec="k", ms=9, label="burst detected")
        ax4.axhline(args.nopt_frac * scan[det, 1].max() if det.any() else 0, color="gray", ls=":",
                    label=f"{args.nopt_frac:.0%} of max")
        if Nopt:
            ax4.axvline(Nopt, color="tab:green", ls="--",
                        label=f"recommended N={Nopt}")
        ax4.axvline(N, color="tab:red", ls="-", lw=0.8, label=f"used N={N}")
        ax4.set_xscale("log")
        ax4.set_xlabel("N (photons per bin)")
        ax4.set_ylabel(f"net excess photons in points > {k:g}σ")
        ax4.legend(fontsize=8)
    else:
        ax4.set_axis_off()

    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    if args.show:
        plt.show()


# --------------------------------------------------------------------------
# Full trigger: background <-> windows iteration, T90
# --------------------------------------------------------------------------

def find_burst(t, gti, sigma=3.0, N=None, dt_def="contiguous", bkg_intervals=None,
               bkg_deg=None, bkg_bin=1.0, bkg_pad=0.25, hist_bin=None, far=1e-3,
               merge_gap=None, fa_mode="robust", n_iter=6,
               N_grid=(3, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100, 150, 200, 300, 500,
                       700, 1000),
               nopt_frac=0.9, choose_N=None, verbose=True):
    """Trigger on the ToAs `t` (s, sorted) inside the GTIs `gti` (n, 2).

    N = None: optimal N from the scan; `choose_N(Nopt)` may return another N
    (e.g. asked to the user). Returns a dict with lc, bkg, hist, windows,
    scan, Nopt, N, src_mask, p_emp, hist_bin.
    """
    say = print if verbose else (lambda *a, **k: None)
    if bkg_intervals:
        bkg = fit_background(t, gti, bkg_bin, include=bkg_intervals, deg=bkg_deg)
        src_mask = []
    else:
        src_mask, bkg = auto_source_mask(t, gti, bkg_bin, deg=bkg_deg)
    say(f"Initial background: poly deg {bkg.deg}, B(0) = {bkg.rate(0.0):.1f} c/s;"
        " source-masked: "
        + (", ".join(f"[{a:.1f},{b:.1f}]" for a, b in src_mask) or "none"))

    scan, Nopt = scan_N(t, bkg, sigma, dt_def, list(N_grid), nopt_frac, gti, hist_bin, far)
    say(f"\nOptimal-N scan at {sigma:g} sigma:")
    say("     N  score  net_excess  noise(mean+-sd)  n_sig   dt_1%(s)   dt_med(s)   eps-     p_FA")
    for row in scan:
        mark = "  <== recommended" if Nopt and int(row[0]) == Nopt else ""
        say(f"{int(row[0]):6d} {row[9]:6.2f} {row[1]:11.0f} {row[7]:8.0f} +-{row[8]:5.0f} {int(row[2]):6d} "
            f"{row[3]:10.4g} {row[4]:11.4g} {row[5]:7.4f} {row[6]:9.2e}{mark}")
    if Nopt is None:
        say("No significant excess for any N in the grid.")
        Nopt = 10
    if N is None:
        N = choose_N(Nopt) if choose_N else Nopt
    say(f"\nUsing N = {N}")

    windows, prev, hist, width = [], None, None, None
    for it in range(n_iter):
        lc = flag_points(adaptive_lc(t, N, dt_def), bkg, sigma, dt_def)
        width = hist_bin or 10 * np.median(lc["dt"])
        gap = merge_gap if merge_gap is not None else 3 * width
        p_pt = lc["p_fa"]
        if fa_mode == "robust" and windows:
            p_pt = max(p_pt, empirical_fa(lc, windows))
        hist = significance_histogram(lc, gti, width, far, p_pt)
        windows = find_windows(lc, hist, gap)
        key = [(round(w["tstart"], 3), round(w["tstop"], 3)) for w in windows]
        say(f"  iter {it}: bkg deg {bkg.deg}, {int(lc['excess'].sum())} "
            f"significant points, windows {key}")
        if key == prev or not windows:
            break
        prev = key
        if bkg_intervals:  # background fixed by the user: iterate only the FA rate
            continue
        mask = list(src_mask)
        for w in windows:
            p = bkg_pad * w["duration"] + width
            mask.append((w["tstart"] - p, w["tstop"] + p))
        bkg = fit_background(t, gti, bkg_bin, exclude=mask, deg=bkg_deg)
    return dict(lc=lc, bkg=bkg, hist=hist, windows=windows, scan=scan, Nopt=Nopt,
                N=N, src_mask=src_mask, p_emp=empirical_fa(lc, windows),
                hist_bin=width)


def t90_from_trigger(t, bkg, windows, frac=0.90, margin=0.5, n_boot=200, seed=1):
    """T90 (or any T<frac>) from the background-subtracted cumulative counts.

    The cumulative excess C(t) = #photons(<t) - integral of B is computed on the
    global trigger window widened by `margin` x its duration on each side (and
    clipped to the data). T_start / T_stop are the first times where C reaches
    (1-frac)/2 and (1+frac)/2 of the total excess, the total being C at the end
    of the widened interval. Errors: standard deviation over `n_boot` bootstrap
    resamplings of the photons (Poisson fluctuations of the cumulative).
    Returns dict(t_start, t_stop, t90, err_start, err_stop, err_t90, total,
    interval) or None when there is no window / no positive excess.
    """
    if not windows:
        return None
    w0 = min(w["tstart"] for w in windows)
    w1 = max(w["tstop"] for w in windows)
    d = w1 - w0
    a = max(w0 - margin * d, t[0])
    b = min(w1 + margin * d, t[-1])
    sel = t[(t >= a) & (t <= b)]
    if sel.size < 10:
        return None
    lo, hi = 0.5 * (1 - frac), 0.5 * (1 + frac)

    def crossing(ts):
        c = np.arange(1, ts.size + 1) - bkg.mean_over(np.full(ts.size, a), ts) * (ts - a)
        tot = (ts.size - bkg.mean_over(a, b) * (b - a))
        if tot <= 0:
            return None
        i1 = int(np.argmax(c >= lo * tot))
        i2 = int(np.argmax(c >= hi * tot))
        return ts[i1], ts[i2], tot

    r = crossing(sel)
    if r is None:
        return None
    s0, s1, tot = r
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        ts = np.sort(rng.choice(sel, sel.size, replace=True))
        rb = crossing(ts)
        if rb is not None:
            bs.append(rb[:2])
    bs = np.array(bs) if bs else np.full((1, 2), np.nan)
    es, ee = np.nanstd(bs[:, 0]), np.nanstd(bs[:, 1])
    et = np.nanstd(bs[:, 1] - bs[:, 0])
    return dict(t_start=float(s0), t_stop=float(s1), t90=float(s1 - s0),
                err_start=float(es), err_stop=float(ee), err_t90=float(et),
                total=float(tot), interval=(float(a), float(b)), frac=frac)
