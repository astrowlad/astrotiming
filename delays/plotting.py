"""Diagnostic and summary plots."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import norm  # noqa: E402

from .ccf import gaussian  # noqa: E402

plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})
C_A, C_B, C_FIT = "#1f6fb4", "#d1495b", "#2a9d55"


def plot_pair(r, extra, path, label_a, label_b):
    """Light curves, CCF with fit window, MC lag distribution."""
    has_var = bool(extra.get("variability", True))
    fig, axs = plt.subplots(5 if has_var else 4, 1, figsize=(9, 17 if has_var else 14))
    ax = axs[0]
    (ta, ra), (tb, rb) = extra["curve_a"], extra["curve_b"]
    ax.plot(ta, ra, color=C_A, lw=1, label=f"A: {label_a} (N={r['nbin_a']})")
    ax.plot(tb, rb, color=C_B, lw=1, label=f"B: {label_b} (N={r['nbin_b']})")
    ax.axvspan(r["core_start"], r["core_stop"], color="0.85", zorder=0, label="core")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Rate [cts/s]")
    ax.set_yscale("log" if max(ra.max(), rb.max()) / max(min(ra.min(), rb.min()), 1e-12) > 50 else "linear")
    ax.legend(fontsize=9)

    ax = axs[1]
    lg, c = extra["ccf_lags"], extra["ccf"]
    ml = r["max_lag"]
    sel = np.abs(lg) <= 1.5 * ml
    ccf_lab = (f"mean CCF of disjoint halves ({r['ccf_method']})" if r.get("autocorr")
               else f"CCF ({r['ccf_method']})")
    ax.plot(lg[sel], c[sel], color="#6a4c93", lw=1, label=ccf_lab)
    mlinfo = extra.get("ml")
    if mlinfo:
        s2 = np.abs(mlinfo["x"]) <= 1.5 * ml
        ax.plot(mlinfo["x"][s2], mlinfo["ys"][s2], color="k", lw=1.2,
                label=f"mean pilot CCF, smoothed ({mlinfo['smooth']:.3g} s): ML, {mlinfo['k']} comp.")
    lo, hi = r["fit_center"] - r["fit_width"], r["fit_center"] + r["fit_width"]
    ax.axvspan(lo, hi, color=C_FIT, alpha=0.12, label="fit window")
    if np.isfinite(r["lag_data"]):
        ax.axvline(r["lag_data"], color=C_FIT, ls="--",
                   label=f"data lag = {r['lag_data']:.4g} s")
    p = extra.get("fit_params")
    if p is not None:
        # the Gaussian actually fitted to the data, drawn only over the fit window
        xx = np.linspace(lo, hi, 400)
        sraw = extra.get("sigma_data_raw", np.nan)
        tag = "" if np.isfinite(r.get("ccf_sigma_data", np.nan)) else "  (unresolved)"
        lab = (rf"Gaussian fit: $\sigma_{{CCF}}$ = {sraw:.3g} s{tag}" if has_var
               else "Gaussian fit (lag)")
        ax.plot(xx, gaussian(xx, *p), color="#d1495b", lw=1.6, label=lab)
    ax.set_xlabel(r"$\tau$ [s]  ($\tau>0$: A lags B)")
    ax.set_ylabel("CCF")
    ax.legend(fontsize=9)

    # zoom on the centre: [center - 2 fit_width, center + 2 fit_width]
    ax = axs[2]
    zlo, zhi = r["fit_center"] - 2 * r["fit_width"], r["fit_center"] + 2 * r["fit_width"]
    z = (lg >= zlo) & (lg <= zhi)
    if z.sum() > 1:
        ax.plot(lg[z], c[z], color="#6a4c93", lw=1, marker="." if z.sum() < 60 else None, ms=3)
        if mlinfo:
            zm = (mlinfo["x"] >= zlo) & (mlinfo["x"] <= zhi)
            ax.plot(mlinfo["x"][zm], mlinfo["ys"][zm], color="k", lw=1.2)
        yv = [c[z]]
        if p is not None:
            g = gaussian(xx, *p)
            ax.plot(xx, g, color="#d1495b", lw=1.6)
            yv.append(g)
        ymin, ymax = min(v.min() for v in yv), max(v.max() for v in yv)
        pad = 0.08 * (ymax - ymin if ymax > ymin else abs(ymax) or 1.0)
        ax.set_ylim(ymin - pad, ymax + pad)
    ax.axvspan(lo, hi, color=C_FIT, alpha=0.12)
    if np.isfinite(r["lag_data"]):
        ax.axvline(r["lag_data"], color=C_FIT, ls="--")
    ax.set_xlim(zlo, zhi)
    ax.set_title(r"zoom: centre $\pm$ 2 fit width", fontsize=9)
    ax.set_xlabel(r"$\tau$ [s]")
    ax.set_ylabel("CCF")

    fit_lag_ok = r.get("mc_estimator") == "fit"
    _mc_hist(axs[3], extra["mc_lags"], extra.get("mc_main"),
             r.get("lag") if fit_lag_ok else r.get("mc_mean"),
             r.get("lag_err") if fit_lag_ok else r.get("mc_sigma"),      # symmetric Gaussian
             (r.get("mc2_median"), r.get("mc2_p16"), r.get("mc2_p84"), r.get("mc2_frac")),
             "0.6", r"$\tau$ [s]", r"$\tau$", f"MC ({r['procedure']})")
    if has_var:
        _mc_hist(axs[4], extra.get("mc_sigma", np.array([])), extra.get("mc_sigma_main"),
                 r.get("var_peak"), (r.get("var_err_lo"), r.get("var_err_hi")),
                 (r.get("var2_median"), r.get("var2_p16"), r.get("var2_p84"), r.get("var2_frac")),
                 "#9d7cc9", r"$\sigma_{CCF}$ [s]  (variability)", r"$\sigma_{CCF}$", "MC",
                 splitconst=extra.get("var_splitconst"), logsplit=extra.get("var_logsplit"))
    fig.suptitle(f"{label_a} vs {label_b}   core [{r['core_start']:.6g}, {r['core_stop']:.6g}] s",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _binned_lc(t, edges):
    h, _ = np.histogram(t, edges)
    return h / np.diff(edges)


def plot_lag_vs_time(rows, path, ev_a=None, ev_b=None, band_a=None, band_b=None, gti=None,
                     title="", key="lag", err="lag_err", ylabel=None, zero_line=True):
    """Lag as a function of time (one curve per band pair)."""
    has_lc = ev_a is not None or ev_b is not None
    fig, axs = plt.subplots(2 if has_lc else 1, 1, figsize=(10, 7 if has_lc else 4.5),
                            sharex=True, squeeze=False,
                            gridspec_kw=dict(height_ratios=[1, 1.3] if has_lc else [1]))
    axs = axs[:, 0]
    tmin = min(r["core_start"] for r in rows)
    tmax = max(r["core_stop"] for r in rows)
    if has_lc:
        ax = axs[0]
        nb = int(np.clip(len(rows) * 10, 50, 2000))
        edges = np.linspace(tmin, tmax, nb + 1)
        cen = 0.5 * (edges[1:] + edges[:-1])
        ax2 = ax.twinx()   # separate axes: A and B may differ by orders of magnitude
        handles = []
        for axx, ev, band, col, lab in ((ax, ev_a, band_a, C_A, "A"), (ax2, ev_b, band_b, C_B, "B")):
            if ev is None:
                continue
            t = ev.time[band.mask(ev)] if band is not None else ev.time
            h, = axx.step(cen, _binned_lc(t, edges), where="mid", color=col, lw=0.8,
                          label=f"{lab}: {band.label if band is not None else ''}")
            axx.set_ylabel(f"Rate {lab} [cts/s]", color=col)
            handles.append(h)
        ax2.grid(False)
        if gti is not None:
            for s, e in gti:
                ax.axvspan(max(s, tmin), min(e, tmax), color="0.92", zorder=0)
        ax.legend(handles=handles, fontsize=9)
    ax = axs[-1]
    pairs = sorted({(r["band_a"], r["band_b"]) for r in rows})
    cmap = plt.get_cmap("viridis", max(2, len(pairs)))
    for k, pr in enumerate(pairs):
        rr = sorted([r for r in rows if (r["band_a"], r["band_b"]) == pr],
                    key=lambda r: r["core_start"])
        x = np.array([r["t_center"] for r in rr])
        xe = np.array([0.5 * (r["core_stop"] - r["core_start"]) for r in rr])
        y = np.array([r.get(key, np.nan) for r in rr], float)
        if isinstance(err, (tuple, list)):          # asymmetric errors (lower, upper)
            ye = np.array([[r.get(err[0], np.nan) for r in rr],
                           [r.get(err[1], np.nan) for r in rr]], float)
        else:
            ye = np.array([r.get(err, np.nan) for r in rr], float)
        ax.errorbar(x, y, xerr=xe, yerr=ye, fmt="o", ms=4, capsize=2,
                    color=cmap(k) if len(pairs) > 1 else "k",
                    label=pr[0] if pr[0] == pr[1] else f"{pr[0]} vs {pr[1]}")
    if zero_line:
        ax.axhline(0, color="0.4", lw=0.8)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel(ylabel or r"Lag $\tau$ [s]  ($\tau>0$: A lags)")
    if len(pairs) <= 12:
        ax.legend(fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_lag_vs_energy(rows_by_window, path, ref_label="", title="", ylabel=None,
                       zero_line=True):
    """Lag-energy spectrum; one series per time window."""
    fig, ax = plt.subplots(figsize=(8, 5))
    keys = list(rows_by_window)
    cmap = plt.get_cmap("plasma", max(2, len(keys) + 1))
    for k, key in enumerate(keys):
        rr = sorted(rows_by_window[key], key=lambda r: r["e_center"])
        e = np.array([r["e_center"] for r in rr])
        elo = e - np.array([r["e_min"] for r in rr])
        ehi = np.array([r["e_max"] for r in rr]) - e
        y = np.array([r["lag"] for r in rr], float)
        ye = np.array([r["lag_err"] for r in rr], float)
        if ye.ndim == 2:                             # rows of (lower, upper) errors
            ye = ye.T
        ax.errorbar(e, y, xerr=[elo, ehi], yerr=ye, fmt="o", ms=4, capsize=2,
                    color=cmap(k) if len(keys) > 1 else "k", label=str(key))
    ax.set_xscale("log")
    if zero_line:
        ax.axhline(0, color="0.4", lw=0.8)
    ax.set_xlabel("Energy [keV]")
    ax.set_ylabel(ylabel or r"Lag vs reference [s]  ($\tau>0$: band lags)")
    if ref_label:
        ax.set_title(f"reference: {ref_label}", fontsize=10)
    if 1 < len(keys) <= 15:
        ax.legend(fontsize=8, title="window")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_lag_map(rows, path, title=""):
    """2D map lag(t, E) for the time- and energy-resolved analysis."""
    ts = sorted({(r["core_start"], r["core_stop"]) for r in rows})
    es = sorted({(r["e_min"], r["e_max"]) for r in rows})
    Z = np.full((len(es), len(ts)), np.nan)
    for r in rows:
        Z[es.index((r["e_min"], r["e_max"])), ts.index((r["core_start"], r["core_stop"]))] = r["lag"]
    fig, ax = plt.subplots(figsize=(10, 5))
    vmax = np.nanmax(np.abs(Z)) if np.isfinite(Z).any() else 1
    # one cell per (window, band): windows and bands may not be contiguous
    for i, (e0, e1) in enumerate(es):
        for j, (t0, t1) in enumerate(ts):
            m = ax.pcolormesh([t0, t1], [e0, e1], Z[i:i + 1, j:j + 1], cmap="RdBu_r",
                              vmin=-vmax, vmax=vmax, shading="flat")
    ax.set_yscale("log")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Energy [keV]")
    fig.colorbar(m, ax=ax, label="Lag [s]")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _splitconst_hist(ax, v, peak, sigma, color, sym, label, fit):
    """--sigma-dist splitconst: all values, asymmetric Gaussian + constant and its two terms."""
    lo, hi, f = fit["lo"], fit["hi"], fit["frac"]
    s_lo, s_hi = sigma
    edges = np.histogram_bin_edges(v, "fd" if v.size > 30 else 10, range=(lo, hi))
    bw = edges[1] - edges[0]
    ax.hist(v, bins=edges, color=color, alpha=0.6, label=f"{label}: {v.size} realizations")
    xx = np.linspace(lo, hi, 800)
    z = 2 / (s_lo + s_hi) * (s_lo * (0.5 - norm.cdf((lo - peak) / s_lo)) + s_hi * (norm.cdf((hi - peak) / s_hi) - 0.5))
    ss = np.where(xx < peak, s_lo, s_hi)
    sn = 2 / (np.sqrt(2 * np.pi) * (s_lo + s_hi)) * np.exp(-0.5 * ((xx - peak) / ss) ** 2) / z
    n = v.size * bw
    ax.plot(xx, n * (f * sn + (1 - f) / (hi - lo)), color=C_FIT, lw=2,
            label=rf"{sym} = ${peak:.4g}_{{-{s_lo:.2g}}}^{{+{s_hi:.2g}}}$ s")
    ax.plot(xx, n * f * sn, color=C_FIT, ls=":", lw=1, label=f"asymmetric Gaussian ({100 * f:.0f}%)")
    ax.axhline(n * (1 - f) / (hi - lo), color="0.35", ls="--", lw=1, label=f"constant ({100 * (1 - f):.0f}%)")
    ax.axvline(peak, color=C_FIT, ls=":", lw=1)
    ax.axvspan(peak - s_lo, peak + s_hi, color=C_FIT, alpha=0.08)
    ax.set_xlim(lo, hi)
    ax.legend(fontsize=8, loc="upper right")


def _logsplit_hist(ax, v, main, peak, sigma, color, sym, label, fit):
    """--sigma-dist logsplit: linear histogram of the values with the asymmetric Gaussian of
    log(sigma) drawn as a density in sigma (p_log(ln x) / x)."""
    m = np.asarray(main if main is not None else v, float)
    m = m[np.isfinite(m)]
    if m.size == 0:
        m = v
    edges = np.histogram_bin_edges(v, "auto")
    ax.hist(v, bins=edges, color="0.75", alpha=0.8, label=f"{label}: all {v.size} realizations")
    if m.size < v.size:
        ax.hist(m, bins=edges, color=color, alpha=0.75, label=f"main population (log bin): {m.size}/{v.size}")
    mu, a, b = fit["m"], fit["s_lo"], fit["s_hi"]
    xx = np.linspace(max(edges[0], 1e-12), edges[-1], 600)
    lx = np.log(xx)
    ss = np.where(lx < mu, a, b)
    pdf = 2.0 / (np.sqrt(2 * np.pi) * (a + b)) * np.exp(-0.5 * ((lx - mu) / ss) ** 2) / xx
    bw = edges[1] - edges[0] if edges.size > 1 else 1.0
    s_lo, s_hi = sigma
    ax.plot(xx, m.size * bw * pdf, color=C_FIT,
            label=(rf"{sym} = ${peak:.4g}_{{-{s_lo:.2g}}}^{{+{s_hi:.2g}}}$ s  "
                   rf"(asym. Gaussian in log, KS p = {fit['ks_p']:.2g})"))
    ax.axvline(peak, color=C_FIT, ls=":", lw=1)
    ax.axvspan(peak - s_lo, peak + s_hi, color=C_FIT, alpha=0.08)
    ax.legend(fontsize=8, loc="upper right")


def _mc_hist(ax, values, main, mean, sigma, second, color, xlabel, sym, label, splitconst=None,
             logsplit=None):
    """
    Histogram of the main population with fine bins and its Gaussian; if values
    fall outside it, an inset shows the full distribution and the legend reports
    the secondary population (median, 16-84% range, fraction).
    """
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Counts")
    if v.size == 0:
        return
    if splitconst is not None:
        _splitconst_hist(ax, v, mean, sigma, color, sym, label, splitconst)
        return
    if logsplit is not None:
        _logsplit_hist(ax, v, main, mean, sigma, color, sym, label, logsplit)
        return
    m = np.asarray(main if main is not None else v, float)
    m = m[np.isfinite(m)]
    if m.size == 0:
        m = v
    edges = np.histogram_bin_edges(m, "auto")
    subset = m.size < v.size
    if subset and edges.size < 12:               # fine binning of the selected population
        edges = np.linspace(m.min(), m.max(), 16) if m.max() > m.min() else edges
    ax.hist(m, bins=edges, color=color, alpha=0.75,
            label=(f"{label}, main population: {m.size}/{v.size}" if subset
                   else f"{label}: all {v.size} realizations"))
    if (isinstance(sigma, (tuple, list)) and mean is not None and np.isfinite(mean)
            and np.all(np.isfinite(sigma)) and min(sigma) > 0):
        s_lo, s_hi = sigma                       # asymmetric (split) Gaussian
        bw = edges[1] - edges[0] if edges.size > 1 else 1.0
        xx = np.linspace(edges[0], edges[-1], 400)
        ss = np.where(xx < mean, s_lo, s_hi)
        pdf = 2.0 / (np.sqrt(2 * np.pi) * (s_lo + s_hi)) * np.exp(-0.5 * ((xx - mean) / ss) ** 2)
        ax.plot(xx, m.size * bw * pdf, color=C_FIT,
                label=rf"{sym} = ${mean:.4g}_{{-{s_lo:.2g}}}^{{+{s_hi:.2g}}}$ s")
        ax.axvline(mean, color=C_FIT, ls=":", lw=1)
        ax.axvspan(mean - s_lo, mean + s_hi, color=C_FIT, alpha=0.08)
    elif mean is not None and sigma is not None and np.isfinite(mean) and sigma > 0:
        bw = edges[1] - edges[0] if edges.size > 1 else 1.0
        xx = np.linspace(edges[0], edges[-1], 400)
        ax.plot(xx, m.size * bw * norm.pdf(xx, mean, sigma), color=C_FIT,
                label=rf"{sym} = {mean:.4g} $\pm$ {sigma:.2g} s")
    med2, lo2, hi2, frac2 = second
    n_out = v.size - m.size
    if n_out > 0:
        if frac2 and np.isfinite(med2):
            ax.plot([], [], " ", label=(f"secondary population ({100 * frac2:.0f}%): median "
                                        f"{med2:.3g} s [{lo2:.3g}, {hi2:.3g}]"))
        else:
            ax.plot([], [], " ", label=f"{n_out} outlying values excluded")
        ins = ax.inset_axes([0.70, 0.42, 0.28, 0.5])
        ins.hist(v, bins="sturges", color="0.55")
        ins.axvspan(m.min(), m.max(), color=color, alpha=0.3)
        ins.set_title("all values", fontsize=7)
        ins.tick_params(labelsize=6)
        ins.grid(alpha=0.2)
    ax.legend(fontsize=8, loc="upper left")
