"""
Analysis orchestration:

  simple       lag between two fixed bands (one window; with several GTIs one
               lag per GTI + the weighted mean)
  energy       lag of each band with respect to a reference band
               (fixed, or "complement" = all bands except the one under study)
  time         lag between two bands as a function of time (Tstep and/or GTI)
  energy-time  both: lag(E, t)
  autocorr     a single series split at each iteration into two disjoint halves
               correlated with each other (formerly ToAs_autocab): lag ~ 0 and variability

In every mode sigma_CCF (width of the Gaussian fit of the CCF) is also saved
for each MC realization: it is the variability measure of the original
_variability files. "Spatial delays" = simple/time with --files-a and
--files-b (two detectors) in the same band.
"""

from __future__ import annotations

import csv
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np

from . import plotting
from .core import LagConfig, PairInput, analyze_pair, combine_lags
from .io import Band, find_trigger, load_events, parse_band
from .windows import common_gti, persistent_windows, transient_windows

CSV_FIELDS = [
    "window", "core_start", "core_stop", "t_center", "band_a", "band_b",
    "e_min", "e_max", "e_center", "lag", "lag_err", "lag_err_lo", "lag_err_hi", "lag_data", "mc_mean",
    "mc_sigma", "mc_mean_err", "mc_median", "mc_n", "mc_n_main",
    # MC distributions: 'fit' = Gaussian (symmetric for lags, asymmetric for sigma_CCF) of ALL
    # values accepted by KS (p > --ks-p);
    # 'bin' = fit rejected, dominant histogram bin; 'all' = fit rejected, no dominant bin
    "mc_estimator", "mc_ks_p", "mc_ks_p_all", "mc_peak", "mc_err_lo", "mc_err_hi",
    "var_ks_p", "var_ks_p_all", "n_a", "n_b",
    "n_a_core", "n_b_core", "nbin_a", "nbin_b", "res", "procedure", "fit",
    "ccf_method", "fit_center", "fit_width", "max_lag", "t_var_a", "t_var_b",
    "bkg_fill_rate_a", "bkg_fill_rate_b",
    # variability: width sigma_CCF of the Gaussian fit (original _variability files)
    # sigma_CCF = var_peak -var_err_lo +var_err_hi (asymmetric Gaussian fit of the MC values)
    "var_peak", "var_err_lo", "var_err_hi",
    # 'fit' (asymmetric fit of all values, KS ok), 'peak' (fit of the dominant bin) or 'mean' (mean +- std, when the distribution is cut at the
    # edges of the measurable range or the peak is outside its 16-84% range)
    "var_estimator",
    "var_mean", "var_sigma", "var_mean_err", "var_sigma_err", "var_median", "var_n",
    # secondary populations (outside the main Gaussian component), if >= 10%
    "mc2_median", "mc2_p16", "mc2_p84", "mc2_frac", "shift_b",
    "var2_median", "var2_p16", "var2_p84", "var2_frac",
    # fraction of realizations whose sigma_CCF is measurable (grid step <= sigma <= half-width)
    "var_frac_resolved",
    "ccf_sigma_data", "autocorr",
    # --sigma-width K: sigma_CCF fitted in [centre - W, centre + W], W = K * sigma_ref_ccf
    "sigma_fit_k", "sigma_fit_width", "sigma_ref_ccf",
    # all self-consistent widths of the mean CCF (the narrowest is used)
    "sigma_ref_scales",
    # width of the mean CCF of all MC realizations (--sigma-width), bootstrap error (--sigma-boot)
    "sigma_mean_ccf", "sigma_mean_ccf_err", "sigma_mean_ccf_err_lo", "sigma_mean_ccf_err_hi",
    "sigma_mean_boot_n", "sigma_mean_n_curves", "sigma_mean_scales", "dt_bin_mean",
    # photon half-sampling (--sigma-pboot): statistical error of sigma_mean_ccf; found = fraction of samples with the width
    "sigma_pboot_err", "sigma_pboot_err_lo", "sigma_pboot_err_hi", "sigma_pboot_median",
    "sigma_pboot_n", "sigma_pboot_req", "sigma_pboot_splits", "sigma_pboot_found",
    # --nbin-snr k: N = ceil((k/f_net)^2); mean bin duration (2N/r in MDP halves); reached?
    "nbin_snr_k", "f_net_a", "f_net_b", "nbin_snr_wanted_a", "nbin_snr_wanted_b",
    "dt_bin_a", "dt_bin_b", "nbin_snr_ok",
    # --sigma-dist splitconst: fraction in the asymmetric Gaussian (the rest in the constant)
    "var_peak_frac",
    # ML recognition of the main peak (fit = ml)
    "ml_k", "ml_smooth", "ml_components",
    # --fit learned: model used (short / long / all)
    "learned_model", "status",
]



def procedure_is_mdp(opts):
    """True when the series are split into halves (MDP, also the auto choice with > 9 photons)."""
    return (opts.get("procedure") or "auto") != "DP"


def _task(args):
    inp, cfg, bkg_user, plot_path, la, lb = args
    t0 = time.time()
    try:
        r, extra = analyze_pair(inp, cfg, bkg_user)
    except Exception as exc:  # a failed window does not block the others
        r = dict(inp.meta)
        r.update(status=f"error: {exc}", lag=np.nan, lag_err=np.nan)
        return r, None
    if plot_path and extra is not None and "ccf" in extra:
        if cfg.progress:
            print("    diagnostic plot...", flush=True)
        try:
            plotting.plot_pair(r, extra, plot_path, la, lb)
        except Exception as exc:
            warnings.warn(f"plot failed ({plot_path}): {exc}")
    r["elapsed_s"] = round(time.time() - t0, 2)
    mc = (extra["mc_lags"], extra["mc_sigma"]) if extra is not None else None
    return r, mc


def build_bands(opts):
    unit = opts.get("energy_unit", "keV")
    mode = opts["mode"]
    if mode == "autocorr":
        if not opts.get("band_a"):
            raise ValueError("autocorr mode requires --band-a")
        b = parse_band(opts["band_a"], unit)
        return [(b, b)]
    if mode in ("simple", "time"):
        if not opts.get("band_a") or not opts.get("band_b"):
            raise ValueError("simple/time modes require --band-a and --band-b")
        return [(parse_band(opts["band_a"], unit), parse_band(opts["band_b"], unit))]
    bands = [parse_band(b, unit) for b in opts.get("bands") or []]
    if len(bands) < 1:
        raise ValueError("energy/energy-time modes require --bands")
    ref = opts.get("ref_band", "complement")
    pairs = []
    if ref == "same":
        # spatial delays vs energy: each band of A against the same band of B (two series)
        if opts.get("same_events", not opts.get("files_b")):
            raise ValueError("--ref-band same needs two series (--files-a and --files-b)")
        return [(b, b) for b in bands]
    if ref in (None, "complement"):
        lo = min(b.emin for b in bands)
        hi = max(b.emax for b in bands)
        if opts.get("ref_range"):
            full = parse_band(opts["ref_range"], unit)
            lo, hi = full.emin, full.emax
        for b in bands:
            pairs.append((b, Band(lo, hi, exclude=(b.emin, b.emax), name=f"ref(all-{b.label})")))
    else:
        r = parse_band(ref, unit)
        for b in bands:
            overlap = b.emin < r.emax and r.emin < b.emax
            if overlap and opts.get("same_events") and not opts.get("allow_overlap"):
                rr = Band(r.emin, r.emax, exclude=(b.emin, b.emax))
                warnings.warn(f"Band {b.label} overlaps the reference: excluding it "
                              "from the reference to avoid correlated noise "
                              "(use --allow-overlap to disable)")
                pairs.append((b, rr))
            else:
                pairs.append((b, r))
    return pairs


def build_windows(opts, ev_a, ev_b):
    src = opts["source"]
    if src == "transient":
        tstart, tstop = opts.get("tstart"), opts.get("tstop")
        return transient_windows(tstart, tstop, opts.get("tstep"),
                                 opts.get("pad_factor", 1.0), opts.get("min_frac", 0.5))
    g = common_gti(ev_a, ev_b)
    return persistent_windows(g, opts.get("tstart"), opts.get("tstop"), opts.get("tstep"),
                              opts.get("min_gti", 0.0), opts.get("gti_bkg", False),
                              opts.get("pad_factor", 1.0), opts.get("min_frac", 0.5),
                              use_gti=opts.get("use_gti", True))


def _t0_and_read_kw(opts):
    """t0 (MET or "auto") and reader options, shared by run() and trigger_t90()."""
    read_kw = dict(energy_column=opts.get("energy_column"), pi_gain=opts.get("pi_gain"),
                   pi_offset=opts.get("pi_offset"), region=opts.get("region"),
                   region_xy=opts.get("region_xy"), min_dt=opts.get("min_dt"),
                   spike_filter={"on": True, "off": False}.get(opts.get("spike_filter")),
                   gap_gti=opts.get("gap_gti"))
    t0 = opts.get("t0", "auto")
    if t0 in ("auto", "trigger", None):
        # --t0-file: trigger taken from another file (e.g. GBM for an HXMT burst),
        # converted to the time system of A via MJDREF
        trig = find_trigger(opts["files_a"], list(opts.get("t0_file") or []) +
                            list(opts.get("files_b") or []))
        if trig is not None:
            t0 = trig
        elif t0 == "trigger":
            raise ValueError("No TRIGTIME in the headers: specify --t0")
        else:
            t0 = "auto"
    return t0, read_kw


def trigger_t90(opts):
    """Core window of a transient from the burst trigger (delays/trigger.py) instead of
    the catalogue T90: T90_start/T90_stop from the background-subtracted cumulative counts
    of series A over the trigger window (--t90-source trigger), or the whole trigger
    window (--trigger-core window). Sets tstart/tstop (when not given) and t90_trigger_*."""
    from . import trigger as tr
    from .io import parse_band
    t0, read_kw = _t0_and_read_kw(opts)
    binned = str(opts.get("binned") or "").lower()
    ev, _ = load_events(opts["files_a"], t0=t0, binned="a" in binned,
                        timepixr=opts.get("timepixr"), **read_kw)
    label = "all energies"
    if opts.get("trigger_band"):
        band = parse_band(opts["trigger_band"])
        ev = ev.select(band.mask(ev))
        label = band.label
    t = np.sort(ev.time)
    gti = np.array(ev.gti, float).reshape(-1, 2)
    gti[:, 0] = np.maximum(gti[:, 0], t[0])
    gti[:, 1] = np.minimum(gti[:, 1], t[-1])
    gti = gti[gti[:, 1] > gti[:, 0]]
    sigma = float(opts.get("trigger_sigma") or 3.0)
    print(f"[delays] trigger on series A ({ev.label}, {label}, {t.size} events) "
          f"at {sigma:g} sigma", flush=True)
    res = tr.find_burst(t, gti, sigma=sigma, N=opts.get("trigger_n"),
                        bkg_intervals=tr.parse_intervals(opts.get("trigger_bkg_intervals")),
                        verbose=bool(opts.get("trigger_verbose")))
    if not res["windows"]:
        raise SystemExit(f"[delays] trigger: no burst found at {sigma:g} sigma "
                         "(lower --trigger-sigma or give --tstart/--tstop)")
    frac = float(opts.get("trigger_frac") or 0.9)
    t90 = tr.t90_from_trigger(t, res["bkg"], res["windows"], frac=frac,
                              margin=float(opts.get("trigger_margin") or 0.5))
    w0 = min(w["tstart"] for w in res["windows"])
    w1 = max(w["tstop"] for w in res["windows"])
    k = int(round(100 * frac))
    print(f"[delays] trigger: N = {res['N']}, windows "
          + ", ".join(f"[{w['tstart']:.4g}, {w['tstop']:.4g}]" for w in res["windows"])
          + f"; global [{w0:.4g}, {w1:.4g}] s")
    if t90 is None:
        raise SystemExit("[delays] trigger: no positive excess for the T90")
    print(f"[delays] trigger: T{k} = {t90['t90']:.4g} +- {t90['err_t90']:.2g} s, "
          f"start {t90['t_start']:.4g} +- {t90['err_start']:.2g} s, "
          f"stop {t90['t_stop']:.4g} +- {t90['err_stop']:.2g} s")
    opts.update(t90_trigger_start=t90["t_start"], t90_trigger_stop=t90["t_stop"],
                t90_trigger_err=t90["err_t90"], t90_trigger_err_start=t90["err_start"],
                t90_trigger_err_stop=t90["err_stop"], t90_trigger_frac=frac,
                t90_trigger_window=[w0, w1], t90_trigger_n=res["N"],
                t90_trigger_sigma=sigma, t90_trigger_band=label)
    if (opts.get("trigger_core") or "t90") == "window":
        s, e = w0, w1
    else:
        s, e = t90["t_start"], t90["t_stop"]
    if opts.get("t90_widen"):
        s, e = s - 0.5 * t90["err_start"], e + 0.5 * t90["err_stop"]
        print("[delays] --t90-widen: widened by half the start/stop errors")
    if opts.get("tstart") is None:
        opts["tstart"] = s
    if opts.get("tstop") is None:
        opts["tstop"] = e
    print(f"[delays] core window [{opts['tstart']:.6g}, {opts['tstop']:.6g}] s (trigger)")
    return opts


def run(opts: dict):
    t_begin = time.time()
    outdir = opts["outdir"]
    os.makedirs(outdir, exist_ok=True)
    t0, read_kw = _t0_and_read_kw(opts)
    print("[delays] reading event files...", flush=True)
    binned = str(opts.get("binned") or "").lower()       # "a", "b" or "ab": ASCII light curves
    tpix = opts.get("timepixr")
    ev_a, ref_mjd = load_events(opts["files_a"], t0=t0, binned="a" in binned, timepixr=tpix, **read_kw)
    same = not opts.get("files_b")
    if same:
        ev_b = ev_a
    else:
        # B in the same time system and with the same t0 (MET) as A
        ev_b, _ = load_events(opts["files_b"], t0=ev_a.t0, ref_mjd=ref_mjd,
                              binned="b" in binned, timepixr=tpix, **read_kw)
        if opts.get("shift_b"):
            # large geometric delays (spacecraft hundreds of light-s apart): bring B close to A so
            # that both fall in the same window; the shift is added back to the results
            s = float(opts["shift_b"])
            ev_b.time = ev_b.time - s
            ev_b.gti = ev_b.gti - s
            if ev_b.trigger_time is not None:
                ev_b.trigger_time -= s
            print(f"[delays] B shifted by -{s:g} s (--shift-b)")
    opts["same_events"] = same
    print(f"[delays] A: {ev_a.label}  {len(ev_a)} events  ({', '.join(map(os.path.basename, ev_a.files))})")
    if not same:
        print(f"[delays] B: {ev_b.label}  {len(ev_b)} events  ({', '.join(map(os.path.basename, ev_b.files))})")
    print(f"[delays] t0 = {ev_a.t0:.6f} (MET), common GTIs: {len(common_gti(ev_a, ev_b))}")

    pairs = build_bands(opts)
    core_manual = list(opts.get("core_manual") or [])
    view = None
    if core_manual:
        import sys
        pfile = opts.get("manual_params")
        if pfile and os.path.isfile(pfile):
            with open(pfile) as f:
                e0 = json.load(f)[0]
            if "tstart" not in e0:
                raise SystemExit(f"{pfile}: no core window saved: delete the file and choose again")
            opts["tstart"], opts["tstop"] = e0["tstart"], e0["tstop"]
            print(f"[delays] core window [{opts['tstart']:.6g}, {opts['tstop']:.6g}] s read from {pfile}")
        elif not sys.stdin.isatty():
            raise SystemExit("--tstart/--tstop manual: an interactive terminal is required "
                             "(in a batch they are asked before the analyses start)")
        else:
            from .interactive import ask_core
            ba0 = pairs[0][0]
            opts["tstart"], opts["tstop"], view = ask_core(
                ev_a.time[ba0.mask(ev_a)], opts, outdir, ba0.label, core_manual)
    windows = build_windows(opts, ev_a, ev_b)
    print(f"[delays] mode={opts['mode']} source={opts['source']} "
          f"windows={len(windows)} band pairs={len(pairs)}")

    cfg = LagConfig(
        nbin_a=opts.get("nbin_a") or opts.get("nbin"), nbin_b=opts.get("nbin_b") or opts.get("nbin"),
        res=opts.get("res"), nsim=opts.get("nsim", 1000), procedure=opts.get("procedure", "auto"),
        fit=opts.get("fit") or "auto", center_fit=opts.get("center_fit") or 0.0,
        ccf_smooth=opts.get("ccf_smooth"),
        fit_width=opts.get("fit_width"), ccf_method=opts.get("ccf", "auto"),
        max_lag=opts.get("max_lag"), n_pilot=opts.get("n_pilot"),
        sigma_width_k=opts.get("sigma_width"), sigma_dist=opts.get("sigma_dist") or "splitnormal",
        sigma_boot=int(opts.get("sigma_boot") or 0), sigma_pboot=int(opts.get("sigma_pboot") or 0),
        sigma_pboot_splits=int(opts.get("sigma_pboot_splits") or 0),
        ks_p=0.01 if opts.get("ks_p") is None else float(opts.get("ks_p")),
        learned_model=opts.get("learned_model") or "auto",
        learned_t90=(opts["t90_catalog_stop"] - opts["t90_catalog_start"])
        if opts.get("t90_catalog_stop") is not None and opts.get("t90_catalog_start") is not None
        else (opts["t90_trigger_stop"] - opts["t90_trigger_start"])
        if opts.get("t90_trigger_stop") is not None else None,
        min_res=max(ev_a.timedel, ev_b.timedel),
    )
    bkg_user = (opts.get("bkg_rate_a"), opts.get("bkg_rate_b"))
    n_tasks = len(windows) * len(pairs)
    plots = opts.get("plots", "auto")
    plot_each = plots == "all" or (plots == "auto" and n_tasks <= 30)
    pair_dir = os.path.join(outdir, "pairs")
    mc_dir = os.path.join(outdir, "mc_lags")
    os.makedirs(mc_dir, exist_ok=True)
    if plot_each:
        os.makedirs(pair_dir, exist_ok=True)

    seeds = np.random.SeedSequence(opts.get("seed")).generate_state(n_tasks)
    tasks = []
    k = 0
    for w in windows:
        for ba, bb in pairs:
            ma = ba.mask(ev_a)
            mb = bb.mask(ev_b)
            ta = ev_a.time[ma]
            tb = ev_b.time[mb]
            # with simulated-background padding, real photons are taken only in
            # the core (the padding may overlap data of adjacent segments)
            lo, hi = (w.core_start, w.core_stop) if w.pad_mode == "bkg" else (w.start, w.stop)
            ta = ta[(ta >= lo) & (ta <= hi)]
            tb = tb[(tb >= lo) & (tb <= hi)]
            meta = dict(window=w.index, core_start=w.core_start, core_stop=w.core_stop,
                        t_center=w.center, band_a=ba.label, band_b=bb.label,
                        e_min=ba.emin, e_max=ba.emax, e_center=ba.center)
            inp = PairInput(ta, tb, w.start, w.stop, w.core_start, w.core_stop, w.padded,
                            w.pad_mode, fill_a=w.fill_intervals(ev_a.gti),
                            fill_b=w.fill_intervals(ev_b.gti),
                            # same band from the same events = the same photon list: it must
                            # be split (MDP) like an autocorrelation, never correlated with itself
                            autocorr=opts["mode"] == "autocorr" or (same and ba == bb),
                            seed=int(seeds[k]), meta=meta,
                            # without --fit: ML of the main peak if A and B are the same
                            # band (autocorrelation, spatial delays), otherwise auto
                            fit_mode=None if opts.get("fit") else ("ml" if ba == bb else "auto"),
                            # variability only when A and B are the same band, unless asked
                            variability=(ba == bb) or bool(opts.get("variability")))
            if opts.get("nbin_snr"):
                # --nbin-snr k: N = ceil((k / f)^2) per series and band (f = net/gross in the core)
                from .report import nbin_for_snr
                ksnr = float(opts["nbin_snr"])
                offs = tuple(float(x) for x in str(opts.get("bkg_offsets") or "2,25").split(","))
                split = inp.autocorr or procedure_is_mdp(opts)
                na = nbin_for_snr(ev_a, ba, (w.core_start, w.core_stop), ksnr, offs, split)
                nb = na if (inp.autocorr and ev_a is ev_b and ba == bb) else \
                    nbin_for_snr(ev_b, bb, (w.core_start, w.core_stop), ksnr, offs, split)
                inp.nbin_a, inp.nbin_b = na["nbin"], nb["nbin"]
                meta.update(nbin_snr_k=ksnr, f_net_a=na["f_net"], f_net_b=nb["f_net"],
                            dt_bin_a=na["dt_bin"], dt_bin_b=nb["dt_bin"],
                            nbin_snr_ok=bool(na["ok"] and nb["ok"]),
                            nbin_snr_wanted_a=na.get("nbin_snr", np.nan),
                            nbin_snr_wanted_b=nb.get("nbin_snr", np.nan))
                print(f"[delays] --nbin-snr {ksnr:g} [{ba.label} / {bb.label}]: f_net = {na['f_net']:.3g} / "
                      f"{nb['f_net']:.3g} -> N = {na['nbin']} / {nb['nbin']} ph/bin, mean bin "
                      f"{1e3 * na['dt_bin']:.3g} / {1e3 * nb['dt_bin']:.3g} ms"
                      + ("" if na["ok"] and nb["ok"] else
                         f"  WARNING: S/N {ksnr:g} per bin not reachable (N capped at "
                         f"{na['nbin_max']} / {nb['nbin_max']} to keep >= 5 bins in the core)"), flush=True)
            name = f"{w.label()}__{_safe(ba.label)}__vs__{_safe(bb.label)}"
            path = os.path.join(pair_dir, name + ".pdf") if plot_each else None
            tasks.append((inp, cfg, bkg_user, path, ba.label, bb.label))
            k += 1

    if opts.get("_return_tasks"):          # ml_train/build_short_dataset.py: the inputs, no analysis
        return tasks
    manual = list(opts.get("manual_keys") or [])
    if opts.get("fit") == "manual" and "fit" not in manual:
        manual.append("fit")
    if manual or core_manual:
        import sys
        from .interactive import apply_parameters, ask_parameters
        pfile = opts.get("manual_params")
        if pfile and os.path.isfile(pfile):
            # parameters chosen before (e.g. phase 1 of run_batch.py): no question asked
            with open(pfile) as f:
                saved = json.load(f)
            if len(saved) != len(tasks):
                raise SystemExit(f"{pfile}: {len(saved)} analyses saved but {len(tasks)} to run "
                                 "(different options?): delete the file and choose again")
            for t, e in zip(tasks, saved):
                apply_parameters(t[0], e)
            print(f"[delays] manual parameters read from {pfile}: "
                  + "; ".join(", ".join(f"{k}={v:.5g}" for k, v in e.items() if k not in ("task", "label"))
                              for e in saved), flush=True)
        elif not sys.stdin.isatty():
            if manual == ["fit"] and opts.get("fit_width") is not None:
                print("[delays] manual fit without a terminal: using --center-fit/--fit-width for all analyses")
                for t in tasks:
                    t[0].fit_center, t[0].fit_width = opts.get("center_fit") or 0.0, opts["fit_width"]
            else:
                raise SystemExit("manual parameters (" + ", ".join(manual) + "): an interactive terminal is "
                                 "required (in a batch they are asked before the analyses start)")
        else:
            cli = dict(nbin_a=opts.get("nbin_a") or opts.get("nbin"), nbin_b=opts.get("nbin_b") or opts.get("nbin"),
                       res=opts.get("res"), sigma_width=opts.get("sigma_width"),
                       center_fit=opts.get("center_fit"), fit_width=opts.get("fit_width"))
            if manual:
                saved = ask_parameters(tasks, cfg, bkg_user, outdir, manual, cli, view=view)
            else:
                saved = [dict(task=i, label=f"{t[4]} vs {t[5]}") for i, t in enumerate(tasks)]
                if view is not None:
                    from .interactive import close_view
                    close_view(view)
            if core_manual:
                for e in saved:
                    e.update(tstart=float(opts["tstart"]), tstop=float(opts["tstop"]))
            if pfile:
                os.makedirs(os.path.dirname(os.path.abspath(pfile)), exist_ok=True)
                with open(pfile, "w") as f:
                    json.dump(saved, f, indent=1, default=float)
                print(f"[delays] manual parameters saved to {pfile}", flush=True)
        if opts.get("manual_only"):
            print("[delays] --manual-only: parameters chosen, analysis not run", flush=True)
            return None

    jobs = opts.get("jobs", 1) or 1
    # progress lines only when analyses run one at a time (no interleaving)
    cfg.progress = jobs == 1 or n_tasks == 1
    print(f"[delays] {n_tasks} analys{'is' if n_tasks == 1 else 'es'} to run "
          f"({cfg.nsim} Monte Carlo realizations each"
          + (f", {jobs} in parallel" if jobs > 1 and n_tasks > 1 else "") + ")", flush=True)
    _RUN_T0[0] = time.time()
    results = []
    if jobs > 1 and n_tasks > 1:
        with ProcessPoolExecutor(jobs) as ex:
            for i, (r, mc) in enumerate(ex.map(_task, tasks)):
                results.append((r, mc))
                _progress(i + 1, n_tasks, r)
    else:
        for i, t in enumerate(tasks):
            if cfg.progress:
                m = t[0].meta
                print(f"  [{i + 1}/{n_tasks}] w{m['window']:03d} [{m['core_start']:.6g},"
                      f"{m['core_stop']:.6g}] {m['band_a']} vs {m['band_b']}: running...", flush=True)
            r, mc = _task(t)
            results.append((r, mc))
            _progress(i + 1, n_tasks, r)

    rows = []
    shift_b = float(opts.get("shift_b") or 0.0)
    if shift_b:
        print(f"[delays] --shift-b {shift_b:g} s: lags above are residuals; the results below and "
              f"in lags.csv / mc_lags include the shift (tau = residual - {shift_b:g} s)")
    for (r, mcs), t in zip(results, tasks):
        if shift_b:
            # B was moved earlier by shift_b: t_A - t_B = (residual lag) - shift_b
            for k in ("lag", "lag_data", "mc_mean", "mc_median", "fit_center",
                      "mc2_median", "mc2_p16", "mc2_p84"):
                if k in r and r[k] is not None and np.isfinite(r[k]):
                    r[k] = r[k] - shift_b
            r["shift_b"] = shift_b
            if mcs is not None:
                mcs = (mcs[0] - shift_b, mcs[1])
        rows.append(r)
        if mcs is None:
            continue
        mc, mc_sig = mcs
        base = f"w{r['window']:03d}__{_safe(r['band_a'])}__vs__{_safe(r['band_b'])}"
        if mc_sig.size and np.isfinite(mc_sig).any():
            hdr = (f"Monte Carlo sigma_CCF [s] (width of the Gaussian fit of the CCF = variability)\n"
                   f"A={r['band_a']}  B={r['band_b']}  core=[{r['core_start']}, {r['core_stop']}]  "
                   f"autocorr={r.get('autocorr')}\n"
                   f"sigma_CCF ({r.get('var_estimator')}): {r.get('var_peak')} -{r.get('var_err_lo')} "
                   f"+{r.get('var_err_hi')}  (mean={r.get('var_mean')} std={r.get('var_sigma')})  "
                   f"sigma_CCF_data={r.get('ccf_sigma_data')}  t_var_min(A)={r.get('t_var_a')}\n"
                   f"sigma_CCF fit window: half-width {r.get('sigma_fit_width')} s = K {r.get('sigma_fit_k')} "
                   f"x sigma of the mean CCF {r.get('sigma_ref_ccf')} (nan: lag window "
                   f"centre={r.get('fit_center')} width={r.get('fit_width')})")
            np.savetxt(os.path.join(mc_dir, base + "_variability.txt"),
                       mc_sig[np.isfinite(mc_sig)], fmt="%.8g", header=hdr)
        if mc.size:
            name = base + "_delay.txt"
            hdr = (f"Monte Carlo lags [s] (lag>0: A lags B)\n"
                   f"A={r['band_a']}  B={r['band_b']}  core=[{r['core_start']}, {r['core_stop']}]\n"
                   f"n_a={r.get('n_a')} n_b={r.get('n_b')} nbin=({r.get('nbin_a')},{r.get('nbin_b')}) "
                   f"res={r.get('res')} procedure={r.get('procedure')} ccf={r.get('ccf_method')}\n"
                   f"fit_center={r.get('fit_center')} fit_width={r.get('fit_width')}\n"
                   f"mu_MC={r.get('mc_mean')} +- {r.get('mc_mean_err')}  "
                   f"sigma_MC={r.get('mc_sigma')} +- {r.get('mc_sigma_err')}  lag_data={r.get('lag_data')}")
            np.savetxt(os.path.join(mc_dir, name), mc, fmt="%.8g", header=hdr)

    print("[delays] writing results and summary plots...", flush=True)
    write_csv(rows, os.path.join(outdir, "lags.csv"))
    summary = make_summary(opts, rows, pairs, windows, ev_a, ev_b, outdir)
    try:
        from .report import write_report
        write_report(opts, ev_a, ev_b, pairs, rows, summary, outdir)
    except Exception as exc:                                   # noqa: BLE001
        print(f"[delays] report failed: {exc}")
    meta = dict(options={k: v for k, v in opts.items() if _jsonable(v)},
                t0_met=ev_a.t0, files_a=ev_a.files, files_b=ev_b.files,
                lag_config=asdict(cfg), summary=summary,
                elapsed_s=round(time.time() - t_begin, 1))
    with open(os.path.join(outdir, "run_info.json"), "w") as f:
        json.dump(meta, f, indent=2, default=_json_default)
    print(f"[delays] done in {time.time() - t_begin:.1f} s -> {outdir}")
    return rows, summary


def make_summary(opts, rows, pairs, windows, ev_a, ev_b, outdir):
    mode = opts["mode"]
    good = [r for r in rows if np.isfinite(r.get("lag", np.nan))]
    summary = {}
    title = f"{ev_a.label}" + ("" if ev_a is ev_b else f" vs {ev_b.label}")
    # combination over several windows (GTIs) for the "single-lag" modes
    for ba, bb in pairs:
        rr = [r for r in good if r["band_a"] == ba.label and r["band_b"] == bb.label]
        if not rr:
            continue
        mu, err, k, chi2 = combine_lags([r["lag"] for r in rr], [r["lag_err"] for r in rr])
        vmu, vlo, vhi = combine_asymmetric([r.get("var_peak", np.nan) for r in rr],
                                           [r.get("var_err_lo", np.nan) for r in rr],
                                           [r.get("var_err_hi", np.nan) for r in rr])
        tv = [r.get("t_var_a", np.nan) for r in rr]
        fr = [r.get("var_frac_resolved", np.nan) for r in rr]
        summary[f"{ba.label} vs {bb.label}"] = dict(
            lag=mu, lag_err=err, n_windows=k, chi2=chi2, dof=max(k - 1, 0),
            variability=vmu, variability_err_lo=vlo, variability_err_hi=vhi,
            frac_resolved=float(np.nanmean(fr)) if np.isfinite(fr).any() else np.nan,
            var_mean_used=any(r.get("var_estimator") == "mean" for r in rr),
            has_var=(ba == bb) or bool(opts.get("variability")),
            t_var_min=float(np.nanmin(tv)) if np.isfinite(tv).any() else np.nan)
    for key, s in summary.items():
        line = f"  {key}:  tau = {s['lag']:.6g} +- {s['lag_err']:.3g} s"
        if s["n_windows"] > 1:
            line += f"   (weighted mean of {s['n_windows']} windows, chi2/dof = {s['chi2']:.1f}/{s['dof']})"
        print(line + "   " + explain(s["lag"], s["lag_err"]))
        if not s["has_var"]:
            continue
        print(f"      variability sigma_CCF = {s['variability']:.6g} -{s['variability_err_lo']:.3g} "
              f"+{s['variability_err_hi']:.3g} s"
              f"   (minimum time scale of the curves: {s['t_var_min']:.4g} s)")
        if s.get("var_mean_used"):
            print("      note: sigma_CCF = mean +- std of the MC values (the distribution is cut at the "
                  "edges of the measurable range [res, fit half-width], its peak is not meaningful)")
        fr = s["frac_resolved"]
        if np.isfinite(fr) and fr < 0.5:
            print(f"      WARNING: sigma_CCF resolved in only {100 * fr:.0f}% of the realizations "
                  "(the Gaussian is narrower than one grid step or wider than the fit window): "
                  "widen the window with --fit ml or --fit manual")
    with open(os.path.join(outdir, "summary.txt"), "w") as f:
        f.write("# pair\tlag[s]\terr[s]\tn_windows\tchi2\tsigma_CCF[s]\terr_lo[s]\terr_hi[s]\t"
                "t_var_min[s]\tnote   (lag > 0: A lags B)\n")
        for key, s in summary.items():
            v = (f"{s['variability']:.8g}\t{s['variability_err_lo']:.8g}\t"
                 f"{s['variability_err_hi']:.8g}\t{s['t_var_min']:.6g}"
                 if s["has_var"] else "-\t-\t-\t-")
            f.write(f"{key}\t{s['lag']:.8g}\t{s['lag_err']:.8g}\t{s['n_windows']}\t"
                    f"{s['chi2']:.4g}\t{v}\t{explain(s['lag'], s['lag_err'])}\n")

    if not good:
        return summary
    multi_window = len(windows) > 1
    if mode in ("time", "energy-time") or (mode in ("simple", "autocorr") and multi_window):
        ba, bb = pairs[0]
        lc_a = ev_a if mode != "energy-time" else None
        lc_b = ev_b if mode not in ("energy-time", "autocorr") else None
        gti = common_gti(ev_a, ev_b)
        plotting.plot_lag_vs_time(good, os.path.join(outdir, "lag_vs_time.pdf"),
                                  lc_a, lc_b, ba, bb, gti, title)
        vg = [r for r in good if np.isfinite(r.get("var_peak", np.nan))]
        if vg:
            plotting.plot_lag_vs_time(vg, os.path.join(outdir, "variability_vs_time.pdf"),
                                      lc_a, lc_b, ba, bb, gti, title, key="var_peak",
                                      err=("var_err_lo", "var_err_hi"), ylabel=r"$\sigma_{CCF}$ [s]", zero_line=False)
    if mode in ("energy", "energy-time"):
        ref = pairs[0][1].label if len({p[1].label for p in pairs}) == 1 else "complement"
        if mode == "energy" or not multi_window:
            comb = []
            for (ba, bb) in pairs:
                s = summary.get(f"{ba.label} vs {bb.label}")
                if s and np.isfinite(s["lag"]):
                    comb.append(dict(e_center=ba.center, e_min=ba.emin, e_max=ba.emax,
                                     lag=s["lag"], lag_err=s["lag_err"]))
            plotting.plot_lag_vs_energy({"all": comb}, os.path.join(outdir, "lag_vs_energy.pdf"),
                                        ref, title)
            vcomb = [dict(e_center=ba.center, e_min=ba.emin, e_max=ba.emax,
                          lag=summary[f"{ba.label} vs {bb.label}"]["variability"],
                          lag_err=(summary[f"{ba.label} vs {bb.label}"]["variability_err_lo"],
                                   summary[f"{ba.label} vs {bb.label}"]["variability_err_hi"]))
                     for ba, bb in pairs if f"{ba.label} vs {bb.label}" in summary]
            if any(np.isfinite(d["lag"]) for d in vcomb):
                plotting.plot_lag_vs_energy({"all": vcomb}, os.path.join(outdir, "variability_vs_energy.pdf"),
                                            ref, title, ylabel=r"$\sigma_{CCF}$ [s]", zero_line=False)
        else:
            byw = {}
            for r in good:
                byw.setdefault(f"[{r['core_start']:.4g},{r['core_stop']:.4g}]", []).append(r)
            plotting.plot_lag_vs_energy(byw, os.path.join(outdir, "lag_vs_energy_per_window.pdf"),
                                        ref, title)
            plotting.plot_lag_map(good, os.path.join(outdir, "lag_map_time_energy.pdf"), title)
    return summary


def combine_asymmetric(values, err_lo, err_hi):
    """
    Weighted mean of asymmetric measurements (weights 1/s^2 with s the mean of the
    two errors); the lower and upper errors are propagated separately. With one
    window it returns the input unchanged.
    """
    v, lo, hi = (np.asarray(a, float) for a in (values, err_lo, err_hi))
    ok = np.isfinite(v) & np.isfinite(lo) & np.isfinite(hi) & (lo + hi > 0)
    if not ok.any():
        return np.nan, np.nan, np.nan
    v, lo, hi = v[ok], lo[ok], hi[ok]
    if v.size == 1:
        return float(v[0]), float(lo[0]), float(hi[0])
    w = 1.0 / (0.5 * (lo + hi)) ** 2
    sw = w.sum()
    return (float(np.sum(w * v) / sw), float(np.sqrt(np.sum((w * lo) ** 2)) / sw),
            float(np.sqrt(np.sum((w * hi) ** 2)) / sw))


def explain(lag, err, nsigma=1.0):
    if not (np.isfinite(lag) and np.isfinite(err)) or err <= 0:
        return ""
    if abs(lag) <= nsigma * err:
        return "compatible with zero"
    return "B arrives first (A lags)" if lag > 0 else "A arrives first (B lags)"


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS + ["elapsed_s"], extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k, "")) for k in CSV_FIELDS + ["elapsed_s"]})


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return f"{v:.8g}"
    return v


def _safe(s):
    return "".join(c if c.isalnum() or c in ".-_" else "_" for c in s)


_RUN_T0 = [None]


def _progress(i, n, r):
    from .core import fmt_time
    lag = r.get("lag", np.nan)
    err = r.get("lag_err", np.nan)
    el = time.time() - _RUN_T0[0] if _RUN_T0[0] else 0.0
    eta = "" if i == n else f", ~{fmt_time(el / i * (n - i))} left"
    print(f"  [{i}/{n} done, elapsed {fmt_time(el)}{eta}] w{r.get('window', 0):03d} "
          f"[{r.get('core_start', 0):.6g},{r.get('core_stop', 0):.6g}] {r.get('band_a')} vs "
          f"{r.get('band_b')}: tau = {lag:.5g} +- {err:.3g} s  ({r.get('status')})", flush=True)


def _jsonable(v):
    try:
        json.dumps(v, default=_json_default)
        return True
    except TypeError:
        return False


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError
