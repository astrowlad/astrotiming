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

from .core import preview_pair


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


def ask_fit_windows(tasks, cfg, bkg_user, outdir, cli_center=None, cli_width=None):
    """For each task show the preview and ask for center and fit width; store them in the task."""
    import matplotlib.pyplot as plt
    if not sys.stdin.isatty():
        if cli_width is None:
            raise SystemExit("Manual fit: an interactive terminal is required (or --fit-width).")
        print("[delays] manual fit without a terminal: using --center-fit/--fit-width for all analyses")
        for t in tasks:
            t[0].fit_center, t[0].fit_width = cli_center or 0.0, cli_width
        return
    gui = _interactive_backend(plt)
    prev_dir = os.path.join(outdir, "manual_preview")
    os.makedirs(prev_dir, exist_ok=True)
    print("\n[delays] manual fit: for each analysis inspect the curves and CCF, then enter the parameters "
          "(Enter = proposed value)")
    for i, t in enumerate(tasks):
        inp, la, lb = t[0], t[4], t[5]
        title = (f"[{i + 1}/{len(tasks)}] {la} vs {lb}   core [{inp.core_start:.6g}, "
                 f"{inp.core_stop:.6g}] s")
        print("\n" + title)
        pv = preview_pair(inp, cfg, bkg_user, n_iter=10)
        if pv is None:
            print("  no photons: analysis skipped (automatic fit)")
            continue
        ml = pv["ml"]
        if ml:
            print(f"  main peak (ML, {ml['k']} components, smoothing {ml['smooth']:.3g} s): "
                  f"center {ml['center']:.5g} s, fit width {ml['width']:.4g} s")
        fig = _draw(plt, pv, title)
        if gui:
            plt.show(block=False)
            plt.pause(0.5)
        else:
            png = os.path.join(prev_dir, f"preview_{i:03d}.png")
            fig.savefig(png, dpi=90)
            print(f"  no display: plot saved to {png}")
        d_center = cli_center if cli_center is not None else (ml["center"] if ml else 0.0)
        d_width = cli_width if cli_width is not None else (ml["width"] if ml else pv["max_lag"] / 4)
        if pv.get("autocorr"):
            inp.fit_center = 0.0              # auto-correlation: always centred on zero
            print("  auto-correlation: Gaussian center fixed at 0 s")
        else:
            inp.fit_center = _ask_float("  Gaussian center [s]", d_center)
        inp.fit_width = _ask_float("  fit width (half-width) [s]", d_width, minimum=2 * pv["res"])
        plt.close(fig)
        cli_center, cli_width = inp.fit_center, inp.fit_width   # proposed for the next one
        cli_center = None   # the proposed center reverts to the ML one, the width keeps your value
    plt.switch_backend("Agg")
