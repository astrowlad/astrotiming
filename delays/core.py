"""
Lag estimate between two photon lists in a window, with Monte Carlo errors.

Monte Carlo procedures (as in the original script):
* MDP: at each iteration the photons of each series are randomly split into two
  halves; (A_0, B_1) and (A_1, B_0) are correlated -> two lags per iteration.
* DP: new photon lists (inhomogeneous Poisson) are simulated from the adaptive
  light curve of the data for both series at each iteration.
* auto: MDP if both series have more than 9 photons, otherwise DP.

Fit window (as `finding_best_fw` + "manual" fit):
* fit="auto": ~50 (MDP) / 100 (DP) pilot realizations, distribution of the lag
  of the absolute CCF maximum -> center = mean, width = 2 sigma; then each
  realization is fitted with a Gaussian + offset in that window;
* fit="ml": the mean CCF of the pilot runs is smoothed and a Gaussian mixture
  (EM + BIC) identifies the main peak; window = center ± 2 sigma of the
  component (delays/peakml.py);
* fit="manual": center and width given by the user (interactive preview);
* fit="maximum": lag of the CCF maximum (also used with a single photon).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from .ccf import ccf, fit_lag, fit_window_from_peaks, peak_lag, sigma_resolved, sigma_window
from .lightcurve import (adaptive_lightcurve, default_nbin, minimal_time_scale,
                         sample_curve, uniform_grid)
from .simulate import poisson_fill, simulate_toas


@dataclass
class LagConfig:
    nbin_a: Optional[int] = None
    nbin_b: Optional[int] = None
    res: Optional[float] = None
    nsim: int = 1000
    procedure: str = "auto"          # auto | MDP | DP
    fit: str = "auto"                # auto | ml | manual | maximum
    ccf_smooth: Optional[float] = None  # smoothing scale (s) for ML peak recognition
    center_fit: float = 0.0
    fit_width: Optional[float] = None
    ccf_method: str = "auto"         # auto | classic | pearson
    max_lag: Optional[float] = None  # default: core duration
    n_pilot: Optional[int] = None
    sigma_width_k: Optional[float] = None  # sigma_CCF fit window = k * sigma of the mean CCF
    sigma_boot: int = 0                   # bootstrap resamplings of the mean MC CCF width (0: none)
    sigma_pboot: int = 0                  # photon bootstrap samples of the mean CCF width (0: none)
    sigma_pboot_splits: int = 0           # realizations averaged in each photon bootstrap sample
    sigma_dist: str = "splitnormal"        # fit of the MC sigma_CCF distribution: splitnormal | splitconst | logsplit
    learned_model: str = "auto"            # --fit learned: short | long | all | auto (catalogue T90 < 2 s)
    learned_t90: Optional[float] = None    # catalogue T90 used by learned_model = auto
    ks_p: float = 0.01                     # MC distributions: the asymmetric-Gaussian fit of ALL values is
                                           # accepted if the KS p-value > ks_p; otherwise main histogram bin
    zero_count_sigma: float = 1.0
    max_grid: int = 2 ** 20
    min_res: float = 0.0             # typically the instrument TIMEDEL
    keep_curves: bool = True
    progress: bool = False           # print pilot / Monte Carlo progress (single process)


@dataclass
class PairInput:
    toa_a: np.ndarray
    toa_b: np.ndarray
    start: float
    stop: float
    core_start: float
    core_stop: float
    padded: bool
    pad_mode: str = "data"          # "data" (transient) | "bkg" | "none"
    autocorr: bool = False          # a single series split into two halves (ToAs_autocab)
    variability: bool = True        # estimate sigma_CCF / minimum time scale (same band only,
                                    # unless the user asks for it explicitly)
    fill_a: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    fill_b: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    bkg_a: float = 0.0
    bkg_b: float = 0.0
    seed: int = 0
    meta: dict = field(default_factory=dict)
    nbin_a: Optional[int] = None        # photons per bin for this analysis (e.g. --nbin-snr)
    nbin_b: Optional[int] = None
    fit_mode: Optional[str] = None      # overrides cfg.fit for this analysis
    fit_center: Optional[float] = None  # manual fit: values chosen for this analysis
    fit_width: Optional[float] = None
    res: Optional[float] = None         # manual parameters chosen for this analysis
    sigma_width_k: Optional[float] = None


def summarize_lags(lags, ks_p=0.01):
    """Summary of the MC lag distribution: same rule as sigma_CCF (see `summarize_variability`)
    but with a SYMMETRIC Gaussian (the MC lag distributions are symmetric; only the CCF width
    sigma_CCF, bounded below, is asymmetric)."""
    return summarize_variability(lags, ks_p, symmetric=True)


def fit_split_normal(x):
    """
    Maximum-likelihood fit of an asymmetric (split) Gaussian to the values x:

        p(x) = 2 / (sqrt(2 pi) (s_lo + s_hi)) * exp(-(x - m)^2 / (2 s^2)),
        s = s_lo for x < m,  s = s_hi for x >= m.

    m is the peak (mode); s_lo and s_hi are the 1-sigma errors below and above it.
    For fixed m the MLE of the widths is analytic: with A_lo = mean over all x of
    (x-m)^2 [x<m] and A_hi likewise, s_lo = sqrt(A_lo^(2/3) (A_lo^(1/3) + A_hi^(1/3)))
    and s_hi symmetrically; the profile likelihood is then -n log(s_lo + s_hi) + const,
    so only m is scanned (grid between the 5th and 95th percentiles + golden section).
    Returns (m, s_lo, s_hi) or NaNs with fewer than 5 values.
    """
    x = np.sort(np.asarray(x, float))
    x = x[np.isfinite(x)]
    n = x.size
    if n < 5 or np.ptp(x) == 0:
        sd = float(np.std(x)) if n > 1 else np.nan
        return (float(np.mean(x)) if n else np.nan), sd, sd

    def widths(m):
        a_lo = np.sum((x[x < m] - m) ** 2) / n
        a_hi = np.sum((x[x >= m] - m) ** 2) / n
        c_lo, c_hi = a_lo ** (1 / 3), a_hi ** (1 / 3)
        # analytic MLE for fixed m (Wallis 2014, two-piece normal)
        s_lo = np.sqrt(a_lo ** (2 / 3) * (c_lo + c_hi)) if a_lo > 0 else 0.0
        s_hi = np.sqrt(a_hi ** (2 / 3) * (c_lo + c_hi)) if a_hi > 0 else 0.0
        return s_lo, s_hi

    def nll(m):
        s_lo, s_hi = widths(m)
        if s_lo <= 0 or s_hi <= 0:
            return np.inf
        return n * np.log(s_lo + s_hi)       # the quadratic term is constant at the MLE

    lo, hi = np.percentile(x, [5, 95])
    grid = np.linspace(lo, hi, 400)
    vals = np.array([nll(m) for m in grid])
    j = int(np.argmin(vals))
    a, b = grid[max(j - 1, 0)], grid[min(j + 1, grid.size - 1)]
    for _ in range(60):                                # golden-section refinement
        c1, c2 = a + 0.382 * (b - a), a + 0.618 * (b - a)
        if nll(c1) < nll(c2):
            b = c2
        else:
            a = c1
    m = 0.5 * (a + b)
    s_lo, s_hi = widths(m)
    return float(m), float(s_lo), float(s_hi)


def fit_split_normal_const(values, lo=None, hi=None):
    """
    Unbinned maximum-likelihood fit of an asymmetric (split) Gaussian plus a constant
    to values bounded in [lo, hi] (the measurable range of sigma_CCF: [res, fit half-width]):

        p(x) = f * SN(x; m, s_lo, s_hi) / Z + (1 - f) / (hi - lo),   lo <= x <= hi,

    SN the split normal (peak m, widths s_lo below and s_hi above), Z its mass inside
    [lo, hi] (truncated). The constant absorbs the realizations whose fit did not follow the
    main peak (caught by the burst envelope or by Poisson noise), spread over the range.
    Returns dict(peak=m, err_lo=s_lo, err_hi=s_hi, frac=f, lo, hi) or None with < 10 values.
    """
    from scipy.optimize import minimize
    from scipy.special import ndtr
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    if x.size < 10 or np.ptp(x) == 0:
        return None
    lo = float(np.min(x)) if lo is None or not np.isfinite(lo) else min(float(lo), float(x.min()))
    hi = float(np.max(x)) if hi is None or not np.isfinite(hi) else max(float(hi), float(x.max()))
    L = hi - lo
    if L <= 0:
        return None
    # widths bounded: not narrower than 2% of the range (otherwise the Gaussian can collapse
    # on a few nearly equal values, the likelihood of a mixture being unbounded) and not
    # wider than the range (otherwise one side is unconstrained by the truncation)
    floor, ceil_ = max(0.02 * L, 1e-12), L

    def unpack(q):
        m = lo + L / (1 + np.exp(-q[0]))
        span = ceil_ - floor
        return (m, floor + span / (1 + np.exp(-q[1])), floor + span / (1 + np.exp(-q[2])),
                1 / (1 + np.exp(-q[3])))

    def nll(q):
        m, sl, sh, f = unpack(q)
        z = 2 / (sl + sh) * (sl * (0.5 - ndtr((lo - m) / sl)) + sh * (ndtr((hi - m) / sh) - 0.5))
        if not z > 0:
            return np.inf
        s = np.where(x < m, sl, sh)
        sn = 2 / (np.sqrt(2 * np.pi) * (sl + sh)) * np.exp(-0.5 * ((x - m) / s) ** 2) / z
        dens = f * sn + (1 - f) / L
        return -np.sum(np.log(np.maximum(dens, 1e-300)))

    def to_q(m, sl, sh, f):
        u = np.clip((m - lo) / L, 1e-4, 1 - 1e-4)
        f = np.clip(f, 1e-3, 1 - 1e-3)
        span = ceil_ - floor
        a = np.clip((sl - floor) / span, 1e-4, 1 - 1e-4)
        b = np.clip((sh - floor) / span, 1e-4, 1 - 1e-4)
        return [np.log(u / (1 - u)), np.log(a / (1 - a)), np.log(b / (1 - b)), np.log(f / (1 - f))]

    counts, edges = np.histogram(x, bins="fd" if x.size > 30 else 10)
    cs = np.convolve(counts, [0.25, 0.5, 0.25], mode="same")
    mode = 0.5 * (edges[np.argmax(cs)] + edges[np.argmax(cs) + 1])
    p16, p50, p84 = np.percentile(x, [16, 50, 84])
    best = None
    for m0 in (mode, p50):
        for f0 in (0.9, 0.6):
            sl0, sh0 = max(m0 - p16, 0.05 * L), max(p84 - m0, 0.05 * L)
            r = minimize(nll, to_q(m0, sl0, sh0, f0), method="Nelder-Mead",
                         options=dict(maxiter=4000, xatol=1e-7, fatol=1e-9))
            if best is None or r.fun < best.fun:
                best = r
    m, sl, sh, f = unpack(best.x)
    return dict(peak=float(m), err_lo=float(sl), err_hi=float(sh), frac=float(f), lo=lo, hi=hi,
                nll=float(best.fun), n=int(x.size))


def split_normal_ks(x, m, s_lo, s_hi):
    """Kolmogorov-Smirnov p-value of the values x against the split normal (m, s_lo, s_hi)."""
    from scipy.stats import kstest, norm
    if not (np.isfinite(m) and np.isfinite(s_lo) and np.isfinite(s_hi) and s_lo > 0 and s_hi > 0):
        return np.nan
    a = s_lo / (s_lo + s_hi)

    def cdf(t):
        t = np.asarray(t, float)
        return np.where(t < m, 2 * a * norm.cdf((t - m) / s_lo),
                        a + 2 * (1 - a) * (norm.cdf((t - m) / s_hi) - 0.5))
    return float(kstest(np.asarray(x, float), cdf).pvalue)


def fit_normal(x):
    """Maximum-likelihood Gaussian of the values x: (mean, std, std)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan, np.nan
    sd = float(np.std(x)) if x.size > 1 else np.nan
    return float(np.mean(x)), sd, sd


def summarize_variability(values, ks_p=0.01, symmetric=False):
    """
    Summary of an MC distribution (sigma_CCF or lags).

    1. The asymmetric (split) Gaussian is fitted to ALL the values first. If the fit is
       good (finite positive widths and Kolmogorov-Smirnov p-value > ks_p) it is used:
       peak -err_lo +err_hi, no value excluded (estimator "fit").
    2. Only if that fit is rejected: when ONE bin of the histogram of all the values
       (Sturges binning, the inset of the plot) holds more counts than all the other bins
       together, that bin is taken as the main population and the values outside it are
       reported as a secondary population if >= 10% (estimator "bin"); otherwise all the
       values are kept (estimator "all"). The split Gaussian is then fitted to the main
       population.
    symmetric=True (lags): a symmetric Gaussian instead (err_lo = err_hi).
    """
    fit = fit_normal if symmetric else fit_split_normal
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    out = dict(mc_mean=np.nan, mc_sigma=np.nan, mc_mean_err=np.nan,
               mc_sigma_err=np.nan, mc_median=np.nan, mc_n=int(v.size), mc_n_main=0,
               mc2_median=np.nan, mc2_p16=np.nan, mc2_p84=np.nan, mc2_frac=0.0,
               mc_peak=np.nan, mc_err_lo=np.nan, mc_err_hi=np.nan,
               mc_estimator="none", mc_ks_p=np.nan, mc_ks_p_all=np.nan)
    if v.size == 0:
        return out, v
    out["mc_median"] = float(np.median(v))
    main, rest = v, v[:0]
    pk, s_lo, s_hi = fit(v)
    p_all = split_normal_ks(v, pk, s_lo, s_hi) if v.size >= 5 else np.nan
    out["mc_ks_p_all"] = p_all
    if np.isfinite(p_all) and p_all > ks_p:
        est, p_main = "fit", p_all
    else:
        est = "all"
        if v.size >= 10 and np.ptp(v) > 0:
            counts, edges = np.histogram(v, bins="sturges")
            j = int(np.argmax(counts))
            if counts.size > 1 and counts[j] > v.size - counts[j]:
                lo, hi = edges[j], edges[j + 1]
                inside = (v >= lo) & ((v < hi) if j < counts.size - 1 else (v <= hi))
                main, rest = v[inside], v[~inside]
                est = "bin"
        if est == "bin":
            pk, s_lo, s_hi = fit(main)
            p_main = split_normal_ks(main, pk, s_lo, s_hi) if main.size >= 5 else np.nan
        else:
            p_main = p_all
    if rest.size >= max(3, 0.10 * v.size):
        out.update(mc2_median=float(np.median(rest)), mc2_p16=float(np.percentile(rest, 16)),
                   mc2_p84=float(np.percentile(rest, 84)), mc2_frac=float(rest.size / v.size))
    n = main.size
    sd = float(np.std(main, ddof=1)) if n > 1 else 0.0
    out.update(mc_mean=float(np.mean(main)), mc_sigma=sd,
               mc_mean_err=sd / np.sqrt(n) if n > 1 else np.nan,
               mc_sigma_err=sd / np.sqrt(2 * (n - 1)) if n > 1 else np.nan,
               mc_n_main=int(n), mc_peak=pk, mc_err_lo=s_lo, mc_err_hi=s_hi,
               mc_estimator=est, mc_ks_p=p_main)
    return out, main


def _estimate_fill_rate(toa, fill, start, stop, core_start, core_stop, user_rate, ul):
    if user_rate is not None and user_rate > 0:
        return user_rate
    if fill.size == 0:
        return 0.0
    # real photons outside the core but inside the window
    covered = (stop - start) - np.sum(fill[:, 1] - fill[:, 0]) - (core_stop - core_start)
    out_core = toa[(toa < core_start) | (toa > core_stop)]
    if covered > 0.05 * (stop - start) and out_core.size >= 5:
        return out_core.size / covered
    # no measurable background: mean level in the core (persistent sources) or upper limit
    inside = toa[(toa >= core_start) & (toa <= core_stop)]
    if inside.size:
        # exposure of the core without the intervals to be filled (gaps between GTIs)
        holes = np.clip(np.minimum(fill[:, 1], core_stop) - np.maximum(fill[:, 0], core_start), 0, None)
        expo = (core_stop - core_start) - holes.sum()
        return inside.size / (expo if expo > 0 else core_stop - core_start)
    return ul / (stop - start)


_T_START = {}


def fmt_time(sec):
    sec = int(round(sec))
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else \
        (f"{sec // 60}m{sec % 60:02d}s" if sec >= 60 else f"{sec}s")


def _progress(label, i, n, enabled):
    """Progress bar for the pilot and Monte Carlo loops, with elapsed time and ETA."""
    if not enabled or n <= 0:
        return
    import sys
    import time
    if i == 1 or label not in _T_START:
        _T_START[label] = time.time()
    tty = sys.stdout.isatty()
    step = max(1, n // (100 if tty else 4))
    if i % step and i != n and i != 1:
        return
    el = time.time() - _T_START[label]
    eta = el / i * (n - i)
    frac = i / n
    bar = "#" * int(25 * frac) + "-" * (25 - int(25 * frac))
    txt = (f"    {label:<19s} [{bar}] {i}/{n} ({100 * frac:3.0f}%)  "
           f"elapsed {fmt_time(el)}, " + ("done" if i == n else f"~{fmt_time(eta)} left"))
    if tty:
        sys.stdout.write("\r" + txt + ("\n" if i == n else ""))
    else:
        sys.stdout.write(txt + "\n")
    sys.stdout.flush()


def _setup(inp: PairInput, cfg: LagConfig, bkg_user=(None, None)):
    """Prepare photons, parameters, curves, CCF and the realization generator."""
    from types import SimpleNamespace
    rng = np.random.default_rng(inp.seed)
    ta = np.sort(np.asarray(inp.toa_a, float))
    tb = np.sort(np.asarray(inp.toa_b, float))
    ta = ta[(ta >= inp.start) & (ta <= inp.stop)]
    tb = tb[(tb >= inp.start) & (tb <= inp.stop)]
    ul = 1.8410  # expected 1-sigma counts for zero events

    # ----------------------------------------------- simulated background (padding)
    rate_a = _estimate_fill_rate(ta, inp.fill_a, inp.start, inp.stop, inp.core_start,
                                 inp.core_stop, bkg_user[0], ul)
    rate_b = _estimate_fill_rate(tb, inp.fill_b, inp.start, inp.stop, inp.core_start,
                                 inp.core_stop, bkg_user[1], ul)
    if inp.fill_a.size:
        ta = np.sort(np.concatenate([ta, poisson_fill(inp.fill_a, rate_a, rng)]))
    if inp.autocorr:
        tb, rate_b = ta, rate_a          # same series (simulated background included)
    elif inp.fill_b.size:
        tb = np.sort(np.concatenate([tb, poisson_fill(inp.fill_b, rate_b, rng)]))

    res_d = dict(inp.meta)
    res_d.update(n_a=int(ta.size), n_b=int(tb.size),
                 n_a_core=int(np.sum((ta >= inp.core_start) & (ta <= inp.core_stop))),
                 n_b_core=int(np.sum((tb >= inp.core_start) & (tb <= inp.core_stop))),
                 bkg_fill_rate_a=rate_a if inp.fill_a.size else 0.0,
                 bkg_fill_rate_b=rate_b if inp.fill_b.size else 0.0,
                 status="ok")
    ctx = SimpleNamespace(rng=rng, ta=ta, tb=tb, res_d=res_d, ok=ta.size >= 1 and tb.size >= 1)
    if not ctx.ok:
        return ctx

    # ----------------------------------------------- parameters
    length = inp.stop - inp.start
    learned = None
    if (inp.fit_mode or cfg.fit) == "learned":
        if not inp.autocorr:
            raise ValueError("--fit learned is trained on auto-correlations only: "
                             "use it with --mode autocorr or the same band for A and B")
        from .learned import model_kind, predict_nbin_res
        kind = model_kind(cfg.learned_model, cfg.learned_t90 if cfg.learned_t90 is not None
                          else inp.core_stop - inp.core_start)
        l_nbin, l_res = predict_nbin_res(ta, inp.start, inp.stop, inp.core_start, inp.core_stop,
                                         seed=inp.seed, kind=kind)
        learned = dict(nbin=l_nbin, res=l_res, model=kind)
    na_b = inp.nbin_a or cfg.nbin_a or (learned["nbin"] if learned else default_nbin(ta.size))
    nb_b = inp.nbin_b or cfg.nbin_b or (learned["nbin"] if learned else default_nbin(tb.size))
    res = inp.res or cfg.res or (learned["res"] if learned else max(length / 4096.0, cfg.min_res))
    res = max(res, length / cfg.max_grid, cfg.min_res)
    method = cfg.ccf_method
    # classic (original) only for transients with real background before/after; for
    # persistent sources the DC component of the non-mean-subtracted CCF creates a
    # triangular base centred at 0 that biases the fit towards zero lags.
    transient = inp.padded and inp.pad_mode == "data"
    if method == "auto":
        method = "classic" if transient else "pearson"
    edge_fix = transient
    max_lag = cfg.max_lag if cfg.max_lag else (inp.core_stop - inp.core_start)
    procedure = cfg.procedure
    if procedure == "auto":
        procedure = "MDP" if min(ta.size, tb.size) > 9 else "DP"
    fit = inp.fit_mode or cfg.fit
    if min(ta.size, tb.size) <= 1:
        fit = "maximum"
        procedure = "DP"
    grid = uniform_grid(inp.start, inp.stop, res)

    def curve(t, nb):
        return adaptive_lightcurve(t, nb, inp.start, inp.stop, inp.core_start,
                                   inp.core_stop, edge_fix, cfg.zero_count_sigma)

    def ccf_of(t1, t2):
        c1 = curve(t1, na_b)
        c2 = curve(t2, nb_b)
        return ccf(sample_curve(*c1, grid), sample_curve(*c2, grid), res, method)

    def realizations(n_iter):
        """Generator of Monte Carlo (t1, t2) pairs."""
        if inp.autocorr and procedure == "MDP":
            # as in ToAs_autocab: at each iteration the series is split into two
            # disjoint halves, correlated with each other (one pair per iteration)
            for _ in range(n_iter):
                m = rng.random(ta.size) < 0.5
                p, q = ta[m], ta[~m]
                yield (p, q) if (p.size >= na_b and q.size >= nb_b) else (None, None)
        elif inp.autocorr:
            ca = curve(ta, na_b)
            for _ in range(n_iter):
                yield simulate_toas(*ca, rng), simulate_toas(*ca, rng)
        elif procedure == "MDP":
            for _ in range(int(np.ceil(n_iter / 2))):
                ma = rng.random(ta.size) < 0.5
                mb = rng.random(tb.size) < 0.5
                a0, a1, b0, b1 = ta[ma], ta[~ma], tb[mb], tb[~mb]
                for p, q in ((a0, b1), (a1, b0)):
                    if p.size >= na_b and q.size >= nb_b:
                        yield p, q
                    else:
                        yield None, None
        else:
            ca, cb = curve(ta, na_b), curve(tb, nb_b)
            for _ in range(n_iter):
                yield simulate_toas(*ca, rng), simulate_toas(*cb, rng)

    def n_yield(n_iter):
        """Number of pairs realizations(n_iter) yields."""
        if procedure == "MDP" and not inp.autocorr:
            return 2 * int(np.ceil(n_iter / 2))
        return n_iter

    def pilot(n_iter, label="pilot realizations"):
        """Peak lags and mean CCF over n_iter pilot realizations."""
        peaks, acc, n = [], None, 0
        tot = n_yield(n_iter)
        for i, (p, q) in enumerate(realizations(n_iter), 1):
            _progress(label, i, tot, cfg.progress)
            if p is None or p.size == 0 or q.size == 0:
                continue
            try:
                lg, c = ccf_of(p, q)
            except ValueError:
                continue
            peaks.append(peak_lag(lg, c, max_lag))
            acc = c.copy() if acc is None else acc + c
            n += 1
        return peaks, (lg, acc / n) if n else (None, None)

    ctx.__dict__.update(learned=learned, na_b=na_b, nb_b=nb_b, res=res, method=method, max_lag=max_lag,
                        procedure=procedure, fit=fit, curve=curve, ccf_of=ccf_of,
                        n_yield=n_yield,
                        realizations=realizations, pilot=pilot)
    return ctx


def _ml_window(ctx, cfg, lags, c, peaks=None):
    """Fit window from the main peak identified with the GMM."""
    from .peakml import find_main_peak
    hint = float(np.median(peaks)) if peaks is not None and len(peaks) else None
    return find_main_peak(lags, c, ctx.res, ctx.max_lag, smooth=cfg.ccf_smooth, peak_hint=hint)


def preview_pair(inp: PairInput, cfg: LagConfig, bkg_user=(None, None), n_iter=20):
    """Data for the manual-fit preview: curves, mean CCF, ML suggestion."""
    ctx = _setup(inp, cfg, bkg_user)
    if not ctx.ok:
        return None
    peaks, (lags, cmean) = ctx.pilot(n_iter)
    if lags is None:
        if inp.autocorr:          # never correlate a curve with itself
            return None
        lags, cmean = ctx.ccf_of(ctx.ta, ctx.tb)
    try:
        ml = _ml_window(ctx, cfg, lags, cmean, peaks)
        if inp.autocorr:
            ml = dict(ml, center=0.0)
    except RuntimeError:
        ml = None
    return dict(autocorr=bool(inp.autocorr), curve_a=ctx.curve(ctx.ta, ctx.na_b), curve_b=ctx.curve(ctx.tb, ctx.nb_b),
                lags=lags, ccf=cmean, ml=ml, res=ctx.res, max_lag=ctx.max_lag,
                nbin_a=ctx.na_b, nbin_b=ctx.nb_b, method=ctx.method,
                core=(inp.core_start, inp.core_stop))


def preview_choice(inp: PairInput, cfg: LagConfig, bkg_user=(None, None), n_iter=100,
                   center=None, width=None):
    """
    Interactive preview of a set of manual parameters (nbin, res, fit window, K): light
    curves, mean CCF of n_iter realizations, Gaussian fit of the mean CCF in the fit window
    (lag and sigma_CCF) and the sigma_CCF window K x sigma (if K). No Monte Carlo distribution.
    center/width None: the ML proposal (center 0 in auto-correlation).
    """
    ctx = _setup(inp, cfg, bkg_user)
    if not ctx.ok:
        return None
    lags, curves, peaks = None, [], []
    for p, q in ctx.realizations(n_iter):
        if p is None or p.size == 0 or q.size == 0:
            continue
        try:
            lg, c = ctx.ccf_of(p, q)
        except ValueError:
            continue
        lags = lg
        curves.append(np.asarray(c, np.float32))
        peaks.append(peak_lag(lg, c, ctx.max_lag))
    if lags is None:
        return None
    cmean = np.mean(curves, 0).astype(float)
    try:
        ml = _ml_window(ctx, cfg, lags, cmean, peaks)
        if inp.autocorr:
            ml = dict(ml, center=0.0)
    except RuntimeError:
        ml = None
    n_core = np.count_nonzero((ctx.ta >= inp.core_start) & (ctx.ta <= inp.core_stop))
    dt_bin = (ctx.na_b * (inp.core_stop - inp.core_start) / n_core
              * (2 if ctx.procedure == "MDP" else 1)) if n_core else 0.0
    pv = dict(autocorr=bool(inp.autocorr), variability=bool(inp.variability),
              curve_a=ctx.curve(ctx.ta, ctx.na_b), curve_b=ctx.curve(ctx.tb, ctx.nb_b), lags=lags,
              ccf=cmean, ml=ml, res=ctx.res, max_lag=ctx.max_lag, nbin_a=ctx.na_b, nbin_b=ctx.nb_b,
              method=ctx.method, procedure=ctx.procedure, core=(inp.core_start, inp.core_stop),
              n_real=len(curves), dt_bin=dt_bin)
    if center is None:
        center = 0.0 if inp.autocorr else (ml["center"] if ml else 0.0)
    if width is None:
        width = ml["width"] if ml else ctx.max_lag / 4
    return preview_refit(pv, center, width, inp.sigma_width_k or cfg.sigma_width_k)


def preview_refit(pv, center, width, k=None):
    """Fits of the preview mean CCF for a new fit window / K (the CCF is not recomputed)."""
    lags, cmean, res = pv["lags"], pv["ccf"], pv["res"]
    mu, sg, pfit = fit_lag(lags, cmean, center, width, res, full=True)
    sw = sref = np.nan
    scales = []
    if k and pv["variability"]:
        sw, sref = sigma_window(lags, cmean, center, width, k, res, pv["max_lag"], scales=scales,
                                min_sigma=2 * pv["dt_bin"])
    sw_use = sw if np.isfinite(sw) else width
    mu_sw, sg_sw, p_sw = fit_lag(lags, cmean, center, sw_use, res, full=True)
    pv.update(center=float(center), width=float(width), lag_mean_ccf=mu, fit_params=pfit,
              k=k, sigma_window=sw, sigma_ref=sref, sigma_scales=scales,
              sigma_mean_ccf=sg_sw, fit_params_sigma=p_sw, sigma_fit_width=sw_use)
    return pv


def _photon_bootstrap(inp, cfg, ctx, center, width, k, s_mean, dt_bin):
    """
    Statistical error of the width of the mean CCF (--sigma-pboot B) by HALF-SAMPLING:
    B times, half of the photons are drawn without replacement (a bootstrap with
    replacement duplicates photons, which make spurious narrow spikes in N-photon curves),
    N is halved too (same mean bin duration), the mean CCF of `sigma_pboot_splits`
    realizations is rebuilt and its self-consistent width closest to s_mean (searched in
    [max(2 dt, s_mean/2), 2 s_mean]) is measured. For half-samples the spread of the estimates
    equals the error of the full-sample estimate (variance factor q/(1-q) = 1).
    The fraction of samples in which the width is found is returned too.
    """
    from .ccf import sigma_window
    rng = np.random.default_rng(int(inp.seed) + 11)
    ns = int(cfg.sigma_pboot_splits or cfg.n_pilot or 50)
    cfg_b = replace(cfg, progress=False, res=ctx.res, sigma_pboot=0, sigma_boot=0)
    na, nb = max(1, int(round(ctx.na_b / 2))), max(1, int(round(ctx.nb_b / 2)))
    out = []

    def half(t):
        return np.sort(rng.choice(t, t.size // 2, replace=False))

    for b in range(int(cfg.sigma_pboot)):
        if cfg.progress:
            print(f"\r    photon half-sampling {b + 1}/{cfg.sigma_pboot}", end="", flush=True)
        ta = half(ctx.ta)
        tb = ta if inp.autocorr else half(ctx.tb)
        inp_b = replace(inp, toa_a=ta, toa_b=tb, nbin_a=na, nbin_b=nb, seed=int(rng.integers(0, 2 ** 31)))
        try:
            cb_ctx = _setup(inp_b, cfg_b)
            if not cb_ctx.ok:
                continue
            _, (lg, cm) = cb_ctx.pilot(ns)
        except (ValueError, RuntimeError):
            continue
        if lg is None:
            continue
        sb = []
        sigma_window(lg, cm, center, width, k, ctx.res, ctx.max_lag, n_grid=12, scales=sb,
                     min_sigma=max(2 * dt_bin, s_mean / 2), max_sigma=2 * s_mean)
        if sb:
            out.append(min(sb, key=lambda x: abs(np.log(x / s_mean))))
    if cfg.progress:
        print("", flush=True)
    v = np.asarray(out, float)
    ok = v.size > 1
    return dict(sigma_pboot_err=float(np.std(v, ddof=1)) if ok else np.nan,
                sigma_pboot_err_lo=float(s_mean - np.percentile(v, 16)) if ok else np.nan,
                sigma_pboot_err_hi=float(np.percentile(v, 84) - s_mean) if ok else np.nan,
                sigma_pboot_median=float(np.median(v)) if v.size else np.nan,
                sigma_pboot_n=int(v.size), sigma_pboot_req=int(cfg.sigma_pboot), sigma_pboot_splits=ns,
                sigma_pboot_found=float(v.size / cfg.sigma_pboot))


def analyze_pair(inp: PairInput, cfg: LagConfig, bkg_user=(None, None)):
    ctx = _setup(inp, cfg, bkg_user)
    res_d = ctx.res_d
    if not ctx.ok:
        res_d.update(status="no_photons", lag=np.nan, lag_err=np.nan)
        return res_d, None
    ta, tb, res, max_lag, fit = ctx.ta, ctx.tb, ctx.res, ctx.max_lag, ctx.fit
    ml_info = None
    lg_m = c_m = None

    # ----------------------------------------------- fit window
    if fit in ("auto", "ml"):
        n_pilot = cfg.n_pilot or (50 if ctx.procedure == "MDP" else 100)
        peaks, (lg_m, c_m) = ctx.pilot(n_pilot)
        center = width = None
        if fit == "ml" and lg_m is not None:
            try:
                ml_info = _ml_window(ctx, cfg, lg_m, c_m, peaks)
                center, width = ml_info["center"], ml_info["width"]
            except RuntimeError:
                ml_info = None
        if center is None:
            try:
                center, width = fit_window_from_peaks(peaks, res)
            except RuntimeError:
                lg, c = (lg_m, c_m) if inp.autocorr and lg_m is not None else ctx.ccf_of(ta, tb)
                center, width = peak_lag(lg, c, max_lag), max_lag / 4
        how = "fit"
    elif fit == "learned":
        from .learned import predict_fit_width
        center = 0.0
        width = predict_fit_width(ta, inp.start, inp.stop, inp.core_start, inp.core_stop,
                                  ctx.na_b, res, seed=inp.seed, kind=ctx.learned["model"])
        res_d["learned_model"] = ctx.learned["model"]
        width = max(width, 3 * res)
        ctx.learned["fit_width"] = width
        if cfg.progress:
            print(f"    learned parameters: N = {ctx.na_b} ph/bin, res = {res:g} s, "
                  f"fit width = {width:.4g} s", flush=True)
        how = "fit"
    elif fit == "manual":
        center = inp.fit_center if inp.fit_center is not None else cfg.center_fit
        width = inp.fit_width if inp.fit_width is not None else cfg.fit_width
        if width is None:
            raise ValueError("fit=manual without fit width")
        how = "fit"
    else:
        center, width, how = 0.0, max_lag, "maximum"
    if inp.autocorr:
        # auto-correlation (and same-band splits): the window is always centred on zero
        center = 0.0
        if ml_info is not None:
            ml_info = dict(ml_info, center=0.0)

    # ----------------------------------------------- lag on the data
    if inp.autocorr:
        # a curve must never be correlated with itself (the shared Poisson noise
        # gives a spurious spike at zero lag): the reference CCF is the mean of
        # the cross-correlations of MDP splits into disjoint halves
        if lg_m is None:
            _, (lg_m, c_m) = ctx.pilot(cfg.n_pilot or 50, label="split CCFs")
        if lg_m is None:
            res_d.update(status="too_few_photons_to_split", lag=np.nan, lag_err=np.nan)
            return res_d, None
        lags_d, c_d = lg_m, c_m
    else:
        lags_d, c_d = ctx.ccf_of(ta, tb)
    # sigma_CCF = sigma of the same Gaussian fitted for the lag, in the same
    # window (as CCF_sigma of global_correlation in the original script)
    lag_data, sig_data, p_data = fit_lag(lags_d, c_d, center, width, res, how, full=True)

    # sigma_CCF in its own window (--sigma-width K): half-width K * sigma of the Gaussian
    # fitted to the reference CCF (mean of the split CCFs in auto-correlation, otherwise
    # the mean pilot CCF if available, else the data CCF), centred on the lag window centre.
    # The lag keeps the window chosen above (method of the maxima, ML or manual).
    sw = sigma_ref = np.nan
    ref_scales = []
    dt_bin = 0.0
    sig_width = width
    k_sig = (inp.sigma_width_k or cfg.sigma_width_k) if inp.variability else None
    if k_sig:
        lg_r, c_r = (lg_m, c_m) if lg_m is not None else (lags_d, c_d)
        ref_scales = []
        # mean bin duration of the light curves (of the halves when split): the narrowest width
        n_core_a = np.count_nonzero((ta >= inp.core_start) & (ta <= inp.core_stop))
        dt_bin = (ctx.na_b * (inp.core_stop - inp.core_start) / n_core_a
                  * (2 if ctx.procedure == "MDP" else 1)) if n_core_a else 0.0
        # only widths resolved by the light curves: sigma >= 2 mean bin durations
        sw, sigma_ref = sigma_window(lg_r, c_r, center, width, k_sig, res, max_lag, scales=ref_scales,
                                     min_sigma=2 * dt_bin)
        if np.isfinite(sw):
            sig_width = sw
            sig_data = fit_lag(lags_d, c_d, center, sw, res)[1]
        if cfg.progress:
            print(f"    sigma_CCF window: K = {k_sig:g} x sigma(mean CCF) = "
                  + (f"{k_sig:g} x {sigma_ref:.4g} = {sw:.4g} s" if np.isfinite(sw)
                     else "fit of the mean CCF failed -> lag window used"), flush=True)

    # ----------------------------------------------- Monte Carlo
    # for each realization the center (lag) and width sigma_CCF of the Gaussian
    # fit are stored, as in the original _autodelay / _variability files
    mc, mc_sig = [], []
    n_sig_fit = n_sig_unres = 0
    tot = ctx.n_yield(cfg.nsim)
    curves, lg_c = [], None          # --sigma-width: CCFs of all realizations, for their mean
    for i, (p, q) in enumerate(ctx.realizations(cfg.nsim), 1):
        _progress("Monte Carlo", i, tot, cfg.progress)
        if p is None or p.size == 0 or q.size == 0:
            continue
        try:
            lg, c = ctx.ccf_of(p, q)
        except ValueError:
            continue
        if k_sig:
            curves.append(np.asarray(c, np.float32))
            lg_c = lg
        mu, sg = fit_lag(lg, c, center, width, res, how)
        mc.append(mu)
        if np.isfinite(sw):
            sg = fit_lag(lg, c, center, sw, res)[1]
            ok_fit = np.isfinite(sg)
        else:
            ok_fit = np.isfinite(mu)
        if ok_fit:
            n_sig_fit += 1
            # sigma_CCF kept only where measurable (one grid step <= sigma <= half-width)
            if sigma_resolved(sg, res, sig_width):
                mc_sig.append(sg)
            else:
                mc_sig.append(np.nan)
                n_sig_unres += 1
    mc = np.asarray(mc, float)
    # width of the MEAN CCF of all Monte Carlo realizations (self-consistent K-sigma window,
    # narrowest width >= 2 mean bin durations) and its bootstrap error over the realizations
    mean_cols = {}
    if k_sig and curves:
        C = np.vstack(curves)
        cmean = C.mean(0)
        sc = []
        _, s_mean = sigma_window(lg_c, cmean, center, width, k_sig, res, max_lag, scales=sc,
                                 min_sigma=2 * dt_bin)
        boots = []
        if np.isfinite(s_mean) and cfg.sigma_boot:
            rng_b = np.random.default_rng(int(inp.seed) + 7)
            for _ in range(int(cfg.sigma_boot)):
                cb = C[rng_b.integers(0, len(C), len(C))].mean(0)
                sb = []
                sigma_window(lg_c, cb, center, width, k_sig, res, max_lag, n_grid=12, scales=sb,
                             min_sigma=max(2 * dt_bin, s_mean / 2), max_sigma=2 * s_mean)
                if sb:
                    boots.append(min(sb, key=lambda x: abs(np.log(x / s_mean))))
        boots = np.asarray(boots, float)
        mean_cols = dict(
            sigma_mean_ccf=float(s_mean),
            sigma_mean_ccf_err=float(np.std(boots, ddof=1)) if boots.size > 1 else np.nan,
            sigma_mean_ccf_err_lo=float(s_mean - np.percentile(boots, 16)) if boots.size > 1 else np.nan,
            sigma_mean_ccf_err_hi=float(np.percentile(boots, 84) - s_mean) if boots.size > 1 else np.nan,
            sigma_mean_boot_n=int(boots.size), sigma_mean_n_curves=int(len(C)),
            sigma_mean_scales=";".join(f"{x:.4g}" for x in sc), dt_bin_mean=float(dt_bin))
        del C, curves
        if np.isfinite(s_mean) and cfg.sigma_pboot:
            mean_cols.update(_photon_bootstrap(inp, cfg, ctx, center, width, k_sig, s_mean, dt_bin))
    mc_sig = np.asarray(mc_sig, float) if inp.variability else np.array([])
    summ, main = summarize_lags(mc, cfg.ks_p)
    vsumm, vmain = summarize_variability(mc_sig[np.isfinite(mc_sig) & (mc_sig > 0)], cfg.ks_p)
    var = dict(var_peak=vsumm["mc_peak"], var_err_lo=vsumm["mc_err_lo"],
               var_err_hi=vsumm["mc_err_hi"],
               var_mean=vsumm["mc_mean"], var_sigma=vsumm["mc_sigma"],
               var_mean_err=vsumm["mc_mean_err"], var_sigma_err=vsumm["mc_sigma_err"],
               var_median=vsumm["mc_median"], var_n=vsumm["mc_n"],
               var2_median=vsumm["mc2_median"], var2_p16=vsumm["mc2_p16"],
               var2_p84=vsumm["mc2_p84"], var2_frac=vsumm["mc2_frac"],
               var_frac_resolved=(1 - n_sig_unres / n_sig_fit)
               if (n_sig_fit and inp.variability) else np.nan,
               var_estimator="fit" if vsumm["mc_estimator"] == "fit" else "peak",
               var_ks_p=vsumm["mc_ks_p"], var_ks_p_all=vsumm["mc_ks_p_all"])
    # The asymmetric-Gaussian peak describes a peaked distribution. If many realizations
    # fall outside the measurable range [res, fit half-width] (the distribution is cut at
    # its edges) or the peak lies outside the 16-84% range of the values, the peak is not
    # meaningful (it jumps between the edges): use mean +- standard deviation instead,
    # as mu_MC +- sigma_MC of the original _variability files.
    if vmain.size >= 2 and var["var_estimator"] != "fit":     # only when the fit of all values was rejected
        p16, p84 = np.percentile(vmain, [16, 84])
        fr = var["var_frac_resolved"]
        if (np.isfinite(fr) and fr < 0.9) or not (p16 <= var["var_peak"] <= p84):
            var.update(var_peak=var["var_mean"], var_err_lo=var["var_sigma"],
                       var_err_hi=var["var_sigma"], var_estimator="mean")
    # --sigma-dist splitconst: asymmetric Gaussian + constant, unbinned ML on [res, W]
    sdist = None
    if cfg.sigma_dist == "splitconst" and inp.variability:
        allv = mc_sig[np.isfinite(mc_sig) & (mc_sig > 0)]
        sdist = fit_split_normal_const(allv, res, sig_width)
        if sdist is not None:
            var.update(var_peak=sdist["peak"], var_err_lo=sdist["err_lo"], var_err_hi=sdist["err_hi"],
                       var_estimator="splitconst", var_peak_frac=sdist["frac"],
                       var2_median=np.nan, var2_p16=np.nan, var2_p84=np.nan, var2_frac=1 - sdist["frac"])
            vmain = allv
    # --sigma-dist logsplit: asymmetric Gaussian in log(sigma_CCF), same rule (fit of all values
    # first, KS test, dominant bin only if rejected); peak = exp(m), errors = exp(m -+ s) - exp(m)
    slog = None
    if cfg.sigma_dist == "logsplit" and inp.variability:
        allv = mc_sig[np.isfinite(mc_sig) & (mc_sig > 0)]
        ls, lmain = summarize_variability(np.log(allv), cfg.ks_p)
        m, a, b = ls["mc_peak"], ls["mc_err_lo"], ls["mc_err_hi"]
        if np.isfinite(m) and np.isfinite(a) and np.isfinite(b):
            pk = float(np.exp(m))
            est = {"fit": "logfit", "bin": "logbin"}.get(ls["mc_estimator"], "logall")
            var.update(var_peak=pk, var_err_lo=pk - float(np.exp(m - a)), var_err_hi=float(np.exp(m + b)) - pk,
                       var_estimator=est, var_ks_p=ls["mc_ks_p"], var_ks_p_all=ls["mc_ks_p_all"],
                       var2_median=float(np.exp(ls["mc2_median"])) if np.isfinite(ls["mc2_median"]) else np.nan,
                       var2_p16=float(np.exp(ls["mc2_p16"])) if np.isfinite(ls["mc2_p16"]) else np.nan,
                       var2_p84=float(np.exp(ls["mc2_p84"])) if np.isfinite(ls["mc2_p84"]) else np.nan,
                       var2_frac=ls["mc2_frac"],
                       # mean / std of the values used (all, or the log bin if the fit was rejected)
                       var_mean=float(np.mean(np.exp(lmain))), var_sigma=float(np.std(np.exp(lmain), ddof=1))
                       if lmain.size > 1 else np.nan)
            vmain = np.exp(lmain)
            slog = dict(m=float(m), s_lo=float(a), s_hi=float(b), ks_p=ls["mc_ks_p_all"], estimator=est)
    ml_cols = {}
    if ml_info is not None:
        ml_cols = dict(ml_k=ml_info["k"], ml_smooth=ml_info["smooth"],
                       ml_components="; ".join(f"{m:.4g}+-{s:.3g}(h={h / ml_info['components'][0][3]:.2f})"
                                               for m, s, _, h in ml_info["components"]))

    ca, cb = ctx.curve(ta, ctx.na_b), ctx.curve(tb, ctx.nb_b)
    res_d.update(
        nbin_a=int(ctx.na_b), nbin_b=int(ctx.nb_b), res=float(res), procedure=ctx.procedure,
        fit=fit if not (fit == "ml" and ml_info is None) else "ml->auto",
        ccf_method=ctx.method, fit_center=float(center), fit_width=float(width),
        max_lag=float(max_lag), lag_data=lag_data,
        ccf_sigma_data=sig_data if (inp.variability and sigma_resolved(sig_data, res, sig_width)) else np.nan,
        sigma_fit_k=float(k_sig) if k_sig else np.nan, sigma_fit_width=float(sw),
        sigma_ref_ccf=float(sigma_ref),
        sigma_ref_scales=";".join(f"{x:.4g}" for x in ref_scales) if k_sig else "",
        t_var_a=minimal_time_scale(ca[0], ca[1], ctx.na_b) if inp.variability else np.nan,
        t_var_b=minimal_time_scale(cb[0], cb[1], ctx.nb_b) if inp.variability else np.nan,
        n_mc_valid=int(np.isfinite(mc).sum()), autocorr=bool(inp.autocorr),
        **summ, **var, **ml_cols, **mean_cols,
    )
    if fit == "maximum" and min(ta.size, tb.size) <= 1:
        # single photon: the lag has no meaningful MC error
        res_d["lag"] = lag_data
        res_d["lag_err"] = summ["mc_sigma"] if np.isfinite(summ["mc_sigma"]) else 0.0
        res_d["status"] = "single_photon"
    elif summ["mc_estimator"] == "fit":
        # asymmetric-Gaussian fit of ALL the MC lags accepted (KS): its peak and 1-sigma widths
        res_d["lag"] = summ["mc_peak"]
        res_d["lag_err_lo"], res_d["lag_err_hi"] = summ["mc_err_lo"], summ["mc_err_hi"]
        res_d["lag_err"] = 0.5 * (summ["mc_err_lo"] + summ["mc_err_hi"])
    else:
        # fit rejected: mean +- std of the main population (dominant bin, or all values)
        res_d["lag"] = summ["mc_mean"]
        res_d["lag_err"] = summ["mc_sigma"]
        res_d["lag_err_lo"] = res_d["lag_err_hi"] = summ["mc_sigma"]
    if not (fit == "maximum" and min(ta.size, tb.size) <= 1):
        if summ["mc_n"] < max(10, 0.2 * cfg.nsim):
            res_d["status"] = "few_valid_mc"
    extra = dict(mc_lags=mc, mc_main=main, mc_sigma=mc_sig, mc_sigma_main=vmain, ml=ml_info,
                 var_splitconst=sdist, var_logsplit=slog,
                 fit_params=p_data, sigma_data_raw=sig_data, variability=inp.variability)
    if cfg.keep_curves:
        extra.update(ccf_lags=lags_d, ccf=c_d, curve_a=ca, curve_b=cb, toa_a=ta, toa_b=tb)
    return res_d, extra


def combine_lags(lags, errs):
    """Weighted mean (1/err^2) of independent lags (e.g. several GTIs)."""
    l = np.asarray(lags, float)
    e = np.asarray(errs, float)
    ok = np.isfinite(l) & np.isfinite(e) & (e > 0)
    if not ok.any():
        return np.nan, np.nan, 0, np.nan
    w = 1.0 / e[ok] ** 2
    mu = float(np.sum(w * l[ok]) / np.sum(w))
    err = float(np.sqrt(1.0 / np.sum(w)))
    k = int(ok.sum())
    chi2 = float(np.sum(w * (l[ok] - mu) ** 2))
    return mu, err, k, chi2
