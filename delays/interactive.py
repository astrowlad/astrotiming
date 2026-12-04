"""
Interactive manual fit: for each analysis it shows light curves and CCF, then asks
for the Gaussian center and fit width from the keyboard (as in the original script).

The proposed value (Enter to accept it) is the one from the ML recognition of the
main peak, or --center-fit / --fit-width if given on the command line.
"""

from __future__ import annotations

import os
import sys

import numpy as np

from .core import preview_choice, preview_pair, preview_refit


def _interactive_backend(plt):
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") or sys.platform == "darwin"
            or sys.platform.startswith("win")):
        return False
    for b in ("TkAgg", "QtAgg", "Qt5Agg", "GTK3Agg", "MacOSX"):
        try:
            plt.switch_backend(b)
            return True
        except Exception:
            continue
    return False


def _ask_float(msg, default, minimum=None):
    while True:
        txt = input(f"{msg} [{default:.6g}]: ").strip() if default is not None else input(f"{msg}: ").strip()
        if not txt and default is not None:
            val = float(default)
        else:
            try:
                val = float(txt)
            except ValueError:
                print("  invalid value, enter a number")
                continue
        if minimum is not None and val < minimum:
            print(f"  must be at least {minimum:.4g} s (2 x resolution)")
            continue
        return val


def _draw(plt, pv, title):
    fig, axs = plt.subplots(3, 1, figsize=(10, 10))
    (ta, ra), (tb, rb) = pv["curve_a"], pv["curve_b"]
    ax = axs[0]
    ax.plot(ta, ra, lw=0.8, color="#1f6fb4", label=f"A (N={pv['nbin_a']})")
    ax.plot(tb, rb, lw=0.8, color="#d1495b", alpha=0.8, label=f"B (N={pv['nbin_b']})")
    ax.axvspan(*pv["core"], color="0.88", zorder=0, label="core")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Rate [cts/s]")
    ax.legend(fontsize=8)
    lg, c, ml, ml_lag = pv["lags"], pv["ccf"], pv["ml"], pv["max_lag"]
    for ax, span in ((axs[1], 1.5 * ml_lag), (axs[2], None)):
        if span is None:
            cen = ml["center"] if ml else 0.0
            span_lo, span_hi = cen - 4 * (ml["width"] if ml else ml_lag / 10), cen + 4 * (ml["width"] if ml else ml_lag / 10)
        else:
            span_lo, span_hi = -span, span
        sel = (lg >= span_lo) & (lg <= span_hi)
        ax.plot(lg[sel], c[sel], lw=0.8, color="#6a4c93", label=f"mean CCF ({pv['method']})")
        if ml:
            s2 = (ml["x"] >= span_lo) & (ml["x"] <= span_hi)
            ax.plot(ml["x"][s2], ml["ys"][s2], lw=1.4, color="k",
                    label=f"smoothed ({ml['smooth']:.3g} s)")
            ax.axvspan(ml["center"] - ml["width"], ml["center"] + ml["width"], color="#2a9d55",
                       alpha=0.15, label=f"ML: {ml['center']:.4g} ± {ml['width']:.3g} s")
            for i, (m, sgm, _, _) in enumerate(ml["components"]):
                if span_lo <= m <= span_hi:
                    ax.axvline(m, color="#2a9d55" if i == 0 else "0.6", lw=1, ls="--")
        ax.set_xlabel(r"$\tau$ [s]  ($\tau>0$: A lags)")
        ax.set_ylabel("CCF")
        ax.grid(alpha=0.3)
    axs[1].legend(fontsize=8)
    axs[2].set_title("zoom on the proposed peak", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def _ask_yes_not(msg):
    while True:
        a = input(f'{msg} ("yes" / "not"): ').strip().lower()
        if a in ("yes", "y", "si", "s"):
            return True
        if a in ("not", "no", "n"):
            return False
        print('  type "yes" or "not"')


def _ask_int(msg, default, minimum=1):
    while True:
        txt = input(f"{msg} [{default}]: ").strip()
        if not txt:
            return int(default)
        try:
            v = int(txt)
        except ValueError:
            print("  invalid value, enter an integer")
            continue
        if v < minimum:
            print(f"  must be >= {minimum}")
            continue
        return v


def _draw_choice(fig, pv, title):
    """Preview of a set of manual parameters, redrawn in the same (open) figure."""
    from .ccf import gaussian
    fig.clf()
    axs = fig.subplots(3, 1)
    (ta, ra), (tb, rb) = pv["curve_a"], pv["curve_b"]
    ax = axs[0]
    ax.plot(ta, ra, lw=0.8, color="#1f6fb4", label=f"A (N={pv['nbin_a']})")
    if not pv["autocorr"]:
        ax.plot(tb, rb, lw=0.8, color="#d1495b", alpha=0.8, label=f"B (N={pv['nbin_b']})")
    ax.axvspan(*pv["core"], color="0.88", zorder=0, label="core")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Rate [cts/s]")
    ax.legend(fontsize=8)
    lg, c = pv["lags"], pv["ccf"]
    cen, w, sw = pv["center"], pv["width"], pv["sigma_fit_width"]
    for ax, (lo, hi) in ((axs[1], (-1.5 * pv["max_lag"], 1.5 * pv["max_lag"])),
                         (axs[2], (cen - 2 * max(w, sw), cen + 2 * max(w, sw)))):
        sel = (lg >= lo) & (lg <= hi)
        ax.plot(lg[sel], c[sel], lw=0.8, color="#6a4c93",
                label=f"mean CCF of {pv['n_real']} realizations ({pv['method']}, res {pv['res']:.3g} s)")
        ax.axvspan(cen - w, cen + w, color="#2a9d55", alpha=0.15, label=f"lag fit window {cen:.4g} ± {w:.4g} s")
        if pv["k"] and np.isfinite(pv["sigma_window"]):
            ax.axvline(cen - sw, color="#9d7cc9", ls="--", lw=1)
            ax.axvline(cen + sw, color="#9d7cc9", ls="--", lw=1,
                       label=f"sigma_CCF window K {pv['k']:g} x {pv['sigma_ref']:.4g} = ± {sw:.4g} s")
        xx = np.linspace(max(lo, cen - w), min(hi, cen + w), 400)
        if pv["fit_params"] is not None:
            ax.plot(xx, gaussian(xx, *pv["fit_params"]), color="#e07a1f", lw=1.4,
                    label=f"fit: lag {pv['lag_mean_ccf']:.4g} s, sigma {abs(pv['fit_params'][2]):.4g} s")
        if pv["k"] and pv["fit_params_sigma"] is not None:
            xs = np.linspace(max(lo, cen - sw), min(hi, cen + sw), 400)
            ax.plot(xs, gaussian(xs, *pv["fit_params_sigma"]), color="#9d7cc9", lw=1.4,
                    label=f"fit in sigma window: sigma_CCF {pv['sigma_mean_ccf']:.4g} s")
        ax.set_xlim(lo, hi)
        ax.set_xlabel(r"$\tau$ [s]  ($\tau>0$: A lags)")
        ax.set_ylabel("CCF")
        ax.grid(alpha=0.3)
    axs[1].legend(fontsize=7)
    axs[2].legend(fontsize=7)
    axs[2].set_title("zoom", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.05, hspace=0.35)
    return fig


PARAM_KEYS = ("nbin", "nbin_a", "nbin_b", "res", "fit", "sigma_width")


def open_view(figsize=(10, 10)):
    """The interactive figure kept open through all the manual choices: (fig, gui)."""
    import matplotlib.pyplot as plt
    gui = _interactive_backend(plt)
    if gui:
        plt.ion()
    else:                               # no display: previews only saved as images
        plt.switch_backend("Agg")
    try:
        fig = plt.figure(figsize=figsize)
    except Exception:                   # display not reachable: same, images only
        plt.ioff()
        plt.switch_backend("Agg")
        gui = False
        fig = plt.figure(figsize=figsize)
    if gui:
        plt.show(block=False)
    return fig, gui


def close_view(view):
    import matplotlib.pyplot as plt
    fig, gui = view
    plt.close(fig)
    if gui:
        plt.ioff()
    plt.switch_backend("Agg")


def _rate_hist(ax, t, lo, hi, nb, color="#2b6cb0"):
    edges = np.linspace(lo, hi, max(int(nb), 5) + 1)
    c, _ = np.histogram(t, edges)
    ax.stairs(c / np.diff(edges), edges, color=color, lw=0.8)
    return edges, c


def _draw_core(fig, t, cs, ce, ref, pad, label, title):
    """Light curve of A with the core window [cs, ce] (orange), its padding (light orange)
    and the catalogue/trigger T90 (dashed): whole context on top, zoom below."""
    fig.clf()
    axs = fig.subplots(2, 1)
    T = max(ce - cs, 1e-3)
    tmin, tmax = (float(t.min()), float(t.max())) if t.size else (cs - 10 * T, ce + 10 * T)
    W = max(5 * T, 10.0)
    views = [(max(tmin, cs - W), min(tmax, ce + W), 400),
             (max(tmin, cs - (pad + 0.5) * T), min(tmax, ce + (pad + 0.5) * T), None)]
    for k, (ax, (lo, hi, nb)) in enumerate(zip(axs, views)):
        if nb is None:              # zoom: about 40 bins in the core
            nb = (hi - lo) / (T / 40.0)
        nb = min(max(nb, 20), 4000)
        sel = t[(t >= lo) & (t <= hi)]
        _rate_hist(ax, sel, lo, hi, nb)
        ax.axvspan(cs - pad * T, cs, color="#f6c27a", alpha=0.25, lw=0, label=f"padding ({pad:g} T)")
        ax.axvspan(ce, ce + pad * T, color="#f6c27a", alpha=0.25, lw=0)
        ax.axvspan(cs, ce, color="#e07a1f", alpha=0.25, lw=0, label=f"core [{cs:.5g}, {ce:.5g}] s")
        if ref is not None:
            for x in ref[1:]:
                ax.axvline(x, color="k", ls="--", lw=0.9)
            ax.plot([], [], "k--", lw=0.9, label=f"{ref[0]} [{ref[1]:.5g}, {ref[2]:.5g}] s")
        ax.set_xlim(lo, hi)
        ax.set_xlabel("time from t0 [s]")
        ax.set_ylabel(f"rate [c/s]  ({label})")
        ax.grid(alpha=0.3)
        ax.set_title("light curve" if k == 0 else "zoom on the core and padding", fontsize=9)
    axs[0].legend(fontsize=7, loc="upper right")
    fig.suptitle(title, fontsize=10)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.06, hspace=0.35)


def ask_core(t, opts, outdir, label, keys=("tstart", "tstop")):
    """--tstart/--tstop manual: choose the core window of a transient on the light curve of A.
    Starts from the catalogue T90 (or the trigger T90 with --t90-source trigger; [0, 10] s
    without either); every value entered redraws the open figure, saved as
    manual_preview/core_<step>.png. Returns (tstart, tstop, view) with the figure still open."""
    t = np.asarray(t, float)
    if opts.get("t90_catalog_start") is not None:
        ref = ("catalogue T90", opts["t90_catalog_start"], opts["t90_catalog_stop"])
    elif opts.get("t90_trigger_start") is not None:
        ref = ("trigger T90", opts["t90_trigger_start"], opts["t90_trigger_stop"])
    else:
        ref = None
    cs = opts.get("tstart") if opts.get("tstart") is not None else (ref[1] if ref else 0.0)
    ce = opts.get("tstop") if opts.get("tstop") is not None else (ref[2] if ref else 10.0)
    pad = float(opts.get("pad_factor") or 1.0)
    prev_dir = os.path.join(outdir, "manual_preview")
    os.makedirs(prev_dir, exist_ok=True)
    view = open_view()
    fig, gui = view
    step = [0]
    name = opts.get("object_name") or ""

    def show():
        import matplotlib.pyplot as plt
        n = int(np.sum((t >= cs) & (t <= ce)))
        _draw_core(fig, t, cs, ce, ref, pad, label,
                   f"{name}  core window [{cs:.6g}, {ce:.6g}] s  (T = {ce - cs:.4g} s, {n} photons)")
        png = os.path.join(prev_dir, f"core_{step[0]:02d}.png")
        fig.savefig(png, dpi=90)
        step[0] += 1
        if gui:
            fig.canvas.draw_idle()
            plt.pause(0.05)
        print(f"    -> core [{cs:.6g}, {ce:.6g}] s, T = {ce - cs:.4g} s, {n} photons in {label}"
              f"   [{os.path.basename(png)}]")

    print("\n[delays] core window (--" + "/--".join(keys) + " manual)"
          + (f": starting from the {ref[0]} [{ref[1]:.6g}, {ref[2]:.6g}] s" if ref else
             ": no T90 available, starting from [0, 10] s")
          + '. "yes" to accept, "not" to enter it again (Enter keeps the value shown)')
    show()
    while not _ask_yes_not("  accept this core window?"):
        if "tstart" in keys:
            cs = _ask_float("  T start [s from t0]", cs)
            show()
        if "tstop" in keys:
            while True:
                v = _ask_float("  T stop [s from t0]", ce)
                if v > cs:
                    break
                print(f"  must be after T start ({cs:.6g} s)")
            ce = v
            show()
    return float(cs), float(ce), view


def ask_parameters(tasks, cfg, bkg_user, outdir, manual, cli=None, n_iter=None, view=None):
    """
    Manual parameters (the options given as "manual": --nbin, --nbin-a, --nbin-b, --res,
    --fit, --sigma-width). For every analysis:
      1. preview with the current values (the first time: defaults / ML proposal), saved as
         manual_preview/preview_<analysis>_<step>.png and shown if there is a display;
      2. "yes": accepted, next analysis; "not": all the manual parameters are asked again
         (Enter keeps the value shown) and a new preview is made.
    N, res and K proposed for the next analysis are the ones you accepted; the fit window is
    proposed again by the ML recognition of the new CCF.
    Returns a list (one dict per analysis) with the chosen values.
    """
    import matplotlib.pyplot as plt
    cli = cli or {}
    prev_dir = os.path.join(outdir, "manual_preview")
    os.makedirs(prev_dir, exist_ok=True)
    n_iter = int(n_iter or cfg.n_pilot or 100)
    carry = dict(nbin_a=cli.get("nbin_a"), nbin_b=cli.get("nbin_b"), res=cli.get("res"),
                 k=cli.get("sigma_width") or (3.0 if "sigma_width" in manual else None))
    print("\n[delays] manual parameters: " + ", ".join("--" + m.replace("_", "-") for m in manual)
          + f". For each analysis: preview ({n_iter} realizations) -> \"yes\" to accept, "
            "\"not\" to enter the parameters again (Enter keeps the value shown)")
    view = view or open_view()          # the figure of the core window, if any, stays open
    fig, gui = view
    chosen = []
    for i, t in enumerate(tasks):
        inp, la, lb = t[0], t[4], t[5]
        head = f"[{i + 1}/{len(tasks)}] {la} vs {lb}   core [{inp.core_start:.6g}, {inp.core_stop:.6g}] s"
        print("\n" + head)
        if "nbin" in manual or "nbin_a" in manual:
            inp.nbin_a = carry["nbin_a"]
        if "nbin" in manual or "nbin_b" in manual:
            inp.nbin_b = carry["nbin_b"] if "nbin_b" in manual else carry["nbin_a"]
        if "res" in manual:
            inp.res = carry["res"]
        if "sigma_width" in manual:
            inp.sigma_width_k = carry["k"]
        center = width = None
        if "fit" in manual:
            center, width = cli.get("center_fit"), cli.get("fit_width")
        step = [0]

        def show(pv):
            """Redraw the open figure, save it, print the numbers."""
            c, w = pv["center"], pv["width"]
            title = (f"{head}\nN = {pv['nbin_a']}" + ("" if pv["autocorr"] else f"/{pv['nbin_b']}")
                     + f", res = {pv['res']:.4g} s, fit window {c:.4g} ± {w:.4g} s"
                     + (f", K = {pv['k']:g}" if pv["k"] else "") + f", {pv['procedure']}")
            _draw_choice(fig, pv, title)
            png = os.path.join(prev_dir, f"preview_{i:03d}_{step[0]:02d}.png")
            fig.savefig(png, dpi=90)
            step[0] += 1
            if gui:
                fig.canvas.draw_idle()
                plt.pause(0.05)
            ml = pv["ml"]
            print(f"    -> N = {pv['nbin_a']}" + ("" if pv["autocorr"] else f"/{pv['nbin_b']}")
                  + f", res {pv['res']:.4g} s, window {c:.5g} ± {w:.4g} s"
                  + (f" (ML {ml['center']:.4g} ± {ml['width']:.4g})" if ml else "")
                  + f": lag {pv['lag_mean_ccf']:.5g} s"
                  + (f", sigma_CCF {pv['sigma_mean_ccf']:.4g} s in ± {pv['sigma_fit_width']:.4g} s" if pv["variability"] else "")
                  + f"   [{os.path.basename(png)}]")

        pv = preview_choice(inp, cfg, bkg_user, n_iter=n_iter, center=center, width=width)
        if pv is None:
            print("  no photons / no valid realization: analysis skipped (automatic parameters)")
        else:
            show(pv)
        while pv is not None and not _ask_yes_not("  accept these parameters?"):
            # every parameter entered updates the open figure at once
            def recompute():
                return preview_choice(inp, cfg, bkg_user, n_iter=n_iter, center=pv["center"], width=pv["width"])
            if "nbin" in manual:
                inp.nbin_a = inp.nbin_b = _ask_int("  photons per bin N", pv["nbin_a"])
                pv = recompute() or pv; show(pv)
            if "nbin_a" in manual:
                inp.nbin_a = _ask_int("  photons per bin N (A)", pv["nbin_a"])
                pv = recompute() or pv; show(pv)
            if "nbin_b" in manual:
                inp.nbin_b = _ask_int("  photons per bin N (B)", pv["nbin_b"])
                pv = recompute() or pv; show(pv)
            if "res" in manual:
                inp.res = _ask_float("  CCF resolution res [s]", pv["res"], minimum=cfg.min_res or None)
                pv = recompute() or pv; show(pv)
            if "sigma_width" in manual:
                inp.sigma_width_k = _ask_float("  K of the sigma_CCF window", pv["k"] or 3.0, minimum=0.5)
                show(preview_refit(pv, pv["center"], pv["width"], inp.sigma_width_k))
            if "fit" in manual:
                if not pv["autocorr"]:
                    c = _ask_float("  Gaussian center [s]", pv["center"])
                    show(preview_refit(pv, c, pv["width"], pv["k"]))
                w = _ask_float("  fit width (half-width) [s]", pv["width"], minimum=2 * pv["res"])
                show(preview_refit(pv, pv["center"], w, pv["k"]))
        if pv is not None:
            center, width = pv["center"], pv["width"]
        entry = dict(task=i, label=f"{la} vs {lb}")
        if pv is not None:
            if "nbin" in manual or "nbin_a" in manual:
                entry["nbin_a"] = int(pv["nbin_a"])
            if "nbin" in manual or "nbin_b" in manual:
                entry["nbin_b"] = int(pv["nbin_b"])
            if "res" in manual:
                entry["res"] = float(pv["res"])
            if "sigma_width" in manual:
                entry["sigma_width_k"] = float(pv["k"])
            if "fit" in manual:
                entry["fit_center"], entry["fit_width"] = float(center), float(width)
            carry.update(nbin_a=entry.get("nbin_a", carry["nbin_a"]), nbin_b=entry.get("nbin_b", carry["nbin_b"]),
                         res=entry.get("res", carry["res"]), k=entry.get("sigma_width_k", carry["k"]))
        apply_parameters(inp, entry)
        chosen.append(entry)
    close_view(view)
    return chosen


def apply_parameters(inp, entry):
    """Set the chosen manual parameters on a PairInput."""
    for k in ("nbin_a", "nbin_b", "res", "sigma_width_k", "fit_center", "fit_width"):
        if entry.get(k) is not None:
            setattr(inp, k, entry[k])
