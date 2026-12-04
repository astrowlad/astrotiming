"""
Burst report written at the end of every run (report.txt, report.json, report_lightcurve.png).

For each series and band of the run:

* background: straight line fitted (weighted least squares on 1 s bins) to the events in
  [core_start - B, core_start - A] and [core_stop + A, core_stop + B] (--bkg-offsets A,B,
  default 2,25 s), clipped to the GTIs; its integral over the core and the error from the
  covariance of the fit;
* counts in the core (the T90 window of the analysis), background-subtracted (net) counts and
  net rate with errors.
"""

import json
import os

import numpy as np

def _intervals_in_gti(intervals, gti):
    out = []
    for a, b in intervals:
        for g0, g1 in np.atleast_2d(gti):
            lo, hi = max(a, g0), min(b, g1)
            if hi > lo:
                out.append((lo, hi))
    return out


def fit_background(t, intervals, binw=1.0):
    """Linear background fit. Returns (a, b, cov, tref, n_used) with B(t) = a + b (t - tref)
    in counts/s, or None if there are fewer than 3 bins."""
    cen, cts, wid = [], [], []
    for lo, hi in intervals:
        nb = max(int(np.floor((hi - lo) / binw)), 1)
        edges = np.linspace(lo, hi, nb + 1)
        c, _ = np.histogram(t, edges)
        cen.append(0.5 * (edges[1:] + edges[:-1])); cts.append(c); wid.append(np.diff(edges))
    if not cen:
        return None
    cen, cts, wid = np.concatenate(cen), np.concatenate(cts).astype(float), np.concatenate(wid)
    if cen.size < 3:
        return None
    tref = float(np.mean(cen))
    rate, var = cts / wid, np.maximum(cts, 1.0) / wid ** 2
    X = np.column_stack([np.ones_like(cen), cen - tref])
    W = 1.0 / var
    cov = np.linalg.inv(X.T @ (X * W[:, None]))
    a, b = cov @ (X.T @ (W * rate))
    return float(a), float(b), cov, tref, int(cts.sum())


def _bkg_at(bk, t):
    a, b, _, tref, _ = bk
    return a + b * (np.asarray(t) - tref)


def _bkg_integral(bk, t0, t1):
    """Integral of the background over [t0, t1] and its error."""
    a, b, cov, tref, _ = bk
    T, m = t1 - t0, 0.5 * (t0 + t1) - tref
    g = np.array([T, T * m])                       # d(integral)/d(a, b)
    return float(a * T + b * T * m), float(np.sqrt(g @ cov @ g))


def series_report(ev, band, core, offsets=(2.0, 25.0)):
    """Background and net counts/rate of one series in one band."""
    t = ev.time[band.mask(ev)]
    c0, c1 = core
    T = c1 - c0
    a, b = offsets
    bint = _intervals_in_gti([(c0 - b, c0 - a), (c1 + a, c1 + b)], ev.gti)
    bk = fit_background(t, bint)
    n_core = int(np.count_nonzero((t >= c0) & (t <= c1)))
    out = dict(series=ev.label, band=band.label if hasattr(band, "label") else f"{band.emin:g}-{band.emax:g}keV",
               core_start=c0, core_stop=c1, duration=T, n_core=n_core,
               gross_rate=n_core / T if T > 0 else np.nan,
               bkg_intervals=[list(x) for x in bint], bkg_offsets=list(offsets))
    if bk is None:
        out.update(bkg_ok=False)
        return out, None, t
    bi, bie = _bkg_integral(bk, c0, c1)
    net = n_core - bi
    net_err = float(np.sqrt(n_core + bie ** 2))
    out.update(bkg_ok=True, bkg_rate=bi / T, bkg_rate_err=bie / T, bkg_slope=bk[1],
               bkg_counts_core=bi, bkg_counts_core_err=bie, bkg_events_used=bk[4],
               net_counts=net, net_counts_err=net_err, net_rate=net / T, net_rate_err=net_err / T,
               snr=net / net_err if net_err > 0 else np.nan)
    return out, bk, t


def nbin_for_snr(ev, band, core, k, offsets=(2.0, 25.0), split=True, min_bins=5):
    """
    Photons per bin from the significance of one bin (--nbin-snr k).

    In the core a fraction f = net / gross of the photons comes from the burst (the rest
    is background, from the linear fit of `series_report`). A bin of N photons has Poisson
    error sqrt(N) on the total and burst signal f N, so its S/N is f sqrt(N): the smallest
    N with S/N >= k is N = ceil((k / f)^2), i.e. the finest time resolution at which every
    bin is significant at k sigma. Mean bin duration N / r (r = gross rate in the core),
    2 N / r in the halves of an MDP split. N is capped so that the core keeps at least
    min_bins bins (per half if split).
    Returns dict(nbin, f_net, gross_rate, dt_bin, n_core, capped, ok).
    """
    rep, _, _ = series_report(ev, band, core, offsets)
    n_core, T = rep["n_core"], rep["duration"]
    r = rep["gross_rate"]
    f = rep["net_counts"] / n_core if rep.get("bkg_ok") and n_core > 0 else np.nan
    n_avail = n_core / (2 if split else 1)
    n_max = max(int(n_avail // min_bins), 1)
    out = dict(f_net=float(f), gross_rate=float(r), n_core=int(n_core), nbin_max=n_max)
    if not (np.isfinite(f) and f > 0):
        out.update(nbin=n_max, capped=True, ok=False)
    else:
        n = int(np.ceil((k / f) ** 2))
        out.update(nbin=min(max(n, 1), n_max), capped=n > n_max, ok=n <= n_max, nbin_snr=n)
    out["dt_bin"] = out["nbin"] * (2 if split else 1) / r if r > 0 else np.nan
    return out


def plot_report(entries, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(entries)
    fig, axes = plt.subplots(n, 1, figsize=(10, 3.2 * n), squeeze=False)
    for ax, (rep, bk, t) in zip(axes[:, 0], entries):
        c0, c1 = rep["core_start"], rep["core_stop"]
        T = c1 - c0
        lo, hi = c0 - max(T, 0.5), c1 + max(T, 0.5)
        dt = max((hi - lo) / 300.0, 1e-4)
        edges = np.arange(lo, hi + dt, dt)
        c, _ = np.histogram(t, edges)
        ax.stairs(c / dt, edges, color="k", lw=0.8, label=f"{dt*1e3:.3g} ms bins")
        if bk is not None:
            xx = np.linspace(lo, hi, 200)
            ax.plot(xx, _bkg_at(bk, xx), color="tab:blue", lw=1, label="background (linear fit)")
        ax.axvspan(c0, c1, color="0.85", zorder=0, label="core (T90 window)")
        ax.set_xlim(lo, hi)
        ax.set_ylabel("rate [cts/s]")
        if rep.get("bkg_ok"):
            ax.set_title(f"{rep['series']}  {rep['band']}:  net rate {rep['net_rate']:.4g} ± {rep['net_rate_err']:.2g} "
                         f"cts/s, bkg {rep['bkg_rate']:.4g} cts/s", fontsize=9)
        ax.legend(fontsize=7, loc="upper right")
    axes[-1, 0].set_xlabel("time - t0 [s]")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _fmt(v, f=".5g"):
    try:
        return format(float(v), f)
    except (TypeError, ValueError):
        return str(v)


def write_report(opts, ev_a, ev_b, pairs, rows, summary, outdir):
    """Report of the run: everything the analysis measured, per series/band; printed and saved."""
    if opts.get("source", "transient") != "transient" or opts.get("tstart") is None:
        return None
    core = (float(opts["tstart"]), float(opts["tstop"]))
    off = opts.get("bkg_offsets") or "2,25"
    offsets = tuple(float(x) for x in str(off).split(","))
    todo, seen = [], set()
    for ba, bb in pairs:
        for ev, band in ((ev_a, ba), (ev_b, bb)):
            key = (id(ev), band.label)
            if key not in seen:
                seen.add(key); todo.append((ev, band))
    entries = [series_report(ev, band, core, offsets) for ev, band in todo]
    reps = [e[0] for e in entries]
    cat = {k: opts.get(k) for k in ("object_name", "t90_catalog_start", "t90_catalog_stop", "t90_catalog_err",
                                    "t90_widen", "t90_trigger_start", "t90_trigger_stop", "t90_trigger_err",
                                    "t90_trigger_err_start", "t90_trigger_err_stop", "t90_trigger_frac",
                                    "t90_trigger_window", "t90_trigger_n", "t90_trigger_sigma",
                                    "t90_trigger_band")}
    doc = dict(object=opts.get("object_name"), mode=opts.get("mode"), t0_met=ev_a.t0,
               files_a=ev_a.files, files_b=ev_b.files, core=list(core), catalogue=cat,
               series=reps, lags=rows, summary=summary)
    with open(os.path.join(outdir, "report.json"), "w") as f:
        json.dump(doc, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    L = []
    L.append(f"# REPORT  {opts.get('object_name') or ''}   mode={opts.get('mode')}   t0 = {ev_a.t0:.6f} (MET)")
    if cat.get("t90_catalog_start") is not None:
        s, e, err = cat["t90_catalog_start"], cat["t90_catalog_stop"], cat["t90_catalog_err"]
        L.append(f"T90 (catalogue) = {e - s:.4g} +- {err:.3g} s  [{s:.4g}, {e:.4g}]"
                 + ("   widened by T90_error/2 per side (--t90-widen)" if cat.get("t90_widen") else ""))
    if cat.get("t90_trigger_start") is not None:
        s, e = cat["t90_trigger_start"], cat["t90_trigger_stop"]
        k = int(round(100 * (cat.get("t90_trigger_frac") or 0.9)))
        w = cat.get("t90_trigger_window") or [np.nan, np.nan]
        L.append(f"T{k} (trigger, {cat.get('t90_trigger_sigma'):g} sigma, N={cat.get('t90_trigger_n')}, "
                 f"{cat.get('t90_trigger_band')}) = {e - s:.4g} +- {cat['t90_trigger_err']:.3g} s  "
                 f"[{s:.4g} +- {cat['t90_trigger_err_start']:.2g}, {e:.4g} +- {cat['t90_trigger_err_stop']:.2g}]"
                 f"; trigger window [{w[0]:.4g}, {w[1]:.4g}]")
    L.append(f"core window [{core[0]:.6g}, {core[1]:.6g}] s, duration {core[1] - core[0]:.4g} s")
    for r in reps:
        L.append(f"\n[{r['series']}  {r['band']}]")
        L.append(f"  counts in the core: {r['n_core']}   gross rate {_fmt(r['gross_rate'])} cts/s")
        if not r.get("bkg_ok"):
            L.append("  background: not measurable (no data in the background intervals)")
            continue
        L.append(f"  background (linear fit, {r['bkg_events_used']} events in "
                 + ", ".join(f"[{a:.4g}, {b:.4g}]" for a, b in r["bkg_intervals"])
                 + f"): {_fmt(r['bkg_rate'])} +- {_fmt(r['bkg_rate_err'], '.2g')} cts/s in the core "
                   f"(slope {_fmt(r['bkg_slope'], '.3g')} cts/s^2)")
        L.append(f"  NET (background-subtracted): {_fmt(r['net_counts'])} +- {_fmt(r['net_counts_err'], '.3g')} counts,"
                 f"  rate {_fmt(r['net_rate'])} +- {_fmt(r['net_rate_err'], '.3g')} cts/s,  S/N {_fmt(r['snr'], '.3g')}")
    L.append("\n[lag analysis]")
    for r in rows:
        L.append(f"  window {r.get('window')} [{_fmt(r.get('core_start'))}, {_fmt(r.get('core_stop'))}] "
                 f"{r.get('band_a')} vs {r.get('band_b')}: status {r.get('status')}")
        L.append(f"    lag = {_fmt(r.get('lag'))} -{_fmt(r.get('lag_err_lo'), '.3g')} +{_fmt(r.get('lag_err_hi'), '.3g')} s"
                 f"  (data {_fmt(r.get('lag_data'))}, MC median {_fmt(r.get('mc_median'))}, n_MC {r.get('mc_n')}, "
                 f"procedure {r.get('procedure')})")
        est = r.get("mc_estimator")
        L.append(f"    MC lag distribution: "
                 + ("Gaussian fit of ALL values accepted" if est == "fit" else
                    "fit of all values REJECTED -> mean +- std of "
                    + (f"the dominant histogram bin ({r.get('mc_n_main')}/{r.get('mc_n')} values)" if est == "bin"
                       else "all values"))
                 + f" (KS p = {_fmt(r.get('mc_ks_p_all'), '.3g')})")
        L.append(f"    sigma_CCF = {_fmt(r.get('var_peak'))} -{_fmt(r.get('var_err_lo'), '.3g')} "
                 f"+{_fmt(r.get('var_err_hi'), '.3g')} s ({r.get('var_estimator')}; mean {_fmt(r.get('var_mean'))} "
                 f"std {_fmt(r.get('var_sigma'), '.3g')}, median {_fmt(r.get('var_median'))}, resolved "
                 f"{_fmt(100 * float(r.get('var_frac_resolved') or np.nan), '.0f')}%), sigma_CCF on data {_fmt(r.get('ccf_sigma_data'))}")
        L.append(f"    MC sigma_CCF distribution: KS p of the asymmetric Gaussian fit of all values = "
                 f"{_fmt(r.get('var_ks_p_all'), '.3g')}"
                 + (" (in log sigma)" if str(r.get("var_estimator")).startswith("log") else "")
                 + ("  (accepted)" if r.get("var_estimator") in ("fit", "logfit") else
                    "  (rejected -> dominant histogram bin of log sigma)" if r.get("var_estimator") == "logbin" else
                    "  (rejected, no dominant bin: fit of all values kept)" if r.get("var_estimator") == "logall" else
                    "  (rejected -> dominant histogram bin / mean)" if r.get("var_estimator") in ("peak", "mean") else ""))
        if r.get("var_estimator") == "splitconst":
            L.append(f"    splitconst: asymmetric Gaussian {_fmt(100 * float(r.get('var_peak_frac') or np.nan), '.0f')}% "
                     f"+ constant {_fmt(100 * float(r.get('var2_frac') or 0), '.0f')}% of the values"
                     + ("   WARNING: constant > 40%, sigma_CCF poorly defined"
                        if float(r.get('var2_frac') or 0) > 0.4 else ""))
        if np.isfinite(float(r.get("sigma_fit_k") or np.nan)):    # only with --sigma-width K
            L.append(f"    sigma_CCF fit window: half-width {_fmt(r.get('sigma_fit_width'), '.4g')} s = "
                         f"K {_fmt(r.get('sigma_fit_k'), 'g')} x sigma of the mean CCF {_fmt(r.get('sigma_ref_ccf'), '.4g')} s"
                         + (f" (self-consistent widths: {r.get('sigma_ref_scales')} s, narrowest used)"
                            if ";" in str(r.get("sigma_ref_scales") or "") else "")
                         + ("" if np.isfinite(float(r.get("sigma_fit_width") or np.nan))
                            else "  (fit of the mean CCF failed: lag window used)"))
        if np.isfinite(float(r.get("sigma_mean_ccf") or np.nan)):
            L.append(f"    width of the mean CCF of the {r.get('sigma_mean_n_curves')} MC realizations: "
                     f"{_fmt(r.get('sigma_mean_ccf'))} -{_fmt(r.get('sigma_mean_ccf_err_lo'), '.2g')} "
                     f"+{_fmt(r.get('sigma_mean_ccf_err_hi'), '.2g')} s (bootstrap, {r.get('sigma_mean_boot_n')} "
                     f"resamplings); all widths: {r.get('sigma_mean_scales')} s (>= 2 bins of "
                     f"{_fmt(1e3 * float(r.get('dt_bin_mean') or np.nan), '.3g')} ms)")
        if np.isfinite(float(r.get("sigma_pboot_err") or np.nan)):
            L.append(f"    photon half-sampling (width found in {r.get('sigma_pboot_n')}/{r.get('sigma_pboot_req')} samples, "
                     f"{r.get('sigma_pboot_splits')} realizations each): sigma_mean_ccf = "
                     f"{_fmt(r.get('sigma_mean_ccf'))} -{_fmt(r.get('sigma_pboot_err_lo'), '.2g')} "
                     f"+{_fmt(r.get('sigma_pboot_err_hi'), '.2g')} s (std {_fmt(r.get('sigma_pboot_err'), '.2g')}, "
                     f"median {_fmt(r.get('sigma_pboot_median'))}) = STATISTICAL error"
                     + ("   WARNING: width found in < 50% of the half-samples, not statistically robust"
                        if float(r.get("sigma_pboot_found") or 0) < 0.5 else ""))
        if r.get("nbin_snr_k") is not None and np.isfinite(float(r.get("nbin_snr_k") or np.nan)):
            dt = float(r.get("dt_bin_a") or np.nan)
            vp = float(r.get("var_peak") or np.nan)
            L.append(f"    --nbin-snr {_fmt(r.get('nbin_snr_k'), 'g')}: f_net = {_fmt(r.get('f_net_a'), '.3g')} -> "
                     f"N = {r.get('nbin_a')} ph/bin (wanted {_fmt(r.get('nbin_snr_wanted_a'), '.0f')}), mean bin "
                     f"{_fmt(1e3 * dt, '.3g')} ms; sigma_CCF / bin = {_fmt(vp / dt, '.2g')}"
                     + ("" if r.get("nbin_snr_ok") else "   WARNING: S/N per bin not reached (N capped)")
                     + ("   WARNING: bin longer than sigma_CCF/2, variability not resolved"
                        if np.isfinite(vp / dt) and vp / dt < 2 else ""))
        L.append(f"    minimum time scale {_fmt(r.get('t_var_a'))} s;  N/bin {r.get('nbin_a')}/{r.get('nbin_b')}, "
                 f"res {_fmt(r.get('res'), '.4g')} s, CCF {r.get('ccf_method')}, fit {r.get('fit')} "
                 f"(centre {_fmt(r.get('fit_center'), '.4g')}, width {_fmt(r.get('fit_width'), '.4g')} s), "
                 f"max lag {_fmt(r.get('max_lag'), '.4g')} s")
        L.append(f"    photons: A {r.get('n_a')} ({r.get('n_a_core')} in the core), B {r.get('n_b')} "
                 f"({r.get('n_b_core')} in the core); fill rate A {_fmt(r.get('bkg_fill_rate_a'))} cts/s")
    txt = "\n".join(L)
    print("\n" + txt)
    with open(os.path.join(outdir, "report.txt"), "w") as f:
        f.write(txt + "\n")
    try:
        plot_report(entries, os.path.join(outdir, "report_lightcurve.png"),
                    title=f"{opts.get('object_name') or ''}  core [{core[0]:.4g}, {core[1]:.4g}] s")
    except Exception as exc:                                   # noqa: BLE001
        print(f"[delays] report plot failed: {exc}")
    return doc
