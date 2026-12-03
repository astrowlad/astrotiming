#!/usr/bin/env python3
"""
run_trigger.py — burst trigger and burst window from FITS event files,
with adaptive N-photon light curves (Leone et al. 2025, A&A, arXiv:2506.04014).

1. background: Poisson ML polynomial fit (degree by BIC) on fine bins, with
   iterative clipping of the source, or on --bkg-intervals;
2. optimal N: among the N that detect the burst (trial-corrected significance of the
   most significant histogram bin, step 5), smallest N recovering --nopt-frac of the
   maximum excess photons net of the background false alarms;
   scan over --N-grid, proposed to the user;
3. adaptive light curve r_i = N/dt_i with the k-sigma equal-density Poisson
   interval [eps-(N,k) r_i, eps+(N,k) r_i] (exact, any N and k);
4. a point is a significant excess when eps- r_i > background in its bin;
5. histogram of the significant points in time; bins above the false-alarm
   threshold (binomial, trial-corrected) give the burst window(s); the
   background is refitted masking them and the procedure is iterated.

Examples
--------
python run_trigger.py --files glg_tte_n3_bn080916009_v01.fit --band 10-900keV --sigma 3
python run_trigger.py --files n3.fit n4.fit --band 10-900keV --sigma 5 --N 100
python run_trigger.py --files hermes.evt --band 3-60keV --bkg-intervals "-50:-5,100:300"
"""

import argparse
import os
import sys

import numpy as np

from delays.io import load_events, parse_band
from delays import trigger as tr


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", nargs="+", required=True,
                    help="event file(s); several files are merged (e.g. NaI n3 n4)")
    ap.add_argument("--band", default=None, help="energy band, e.g. 10-900keV")
    ap.add_argument("--t0", default="auto",
                    help="auto (TRIGTIME, else GTI start), trigger, tstart, MET or UTC")
    ap.add_argument("--tmin", type=float, default=None, help="s from t0")
    ap.add_argument("--tmax", type=float, default=None, help="s from t0")
    ap.add_argument("--sigma", type=float, default=3.0,
                    help="significance level k (any real > 0, default 3)")
    ap.add_argument("--N", type=int, default=None,
                    help="photons per bin; if omitted the optimal N is proposed")
    ap.add_argument("--N-grid",
                    default="3,5,7,10,15,20,30,40,50,70,100,150,200,300,500,700,1000")
    ap.add_argument("--nopt-frac", type=float, default=0.9,
                    help="optimal N = smallest N (among those detecting the burst) recovering this fraction of the "
                         "maximum net excess (default 0.9)")
    ap.add_argument("--yes", action="store_true",
                    help="accept the recommended N without asking")
    ap.add_argument("--dt-def", choices=["contiguous", "paper"], default="contiguous")
    ap.add_argument("--bkg-intervals", default=None,
                    help='e.g. "-25:-5,150:300" (s from t0); default automatic')
    ap.add_argument("--bkg-deg", type=int, default=None,
                    help="background polynomial degree (default: BIC in 0..4)")
    ap.add_argument("--bkg-bin", type=float, default=1.0,
                    help="fine bin (s) for the background fit")
    ap.add_argument("--bkg-pad", type=float, default=0.25,
                    help="window padding for the background refit (fraction of "
                         "its duration)")
    ap.add_argument("--hist-bin", type=float, default=None,
                    help="histogram bin (s); default 10 x median adaptive bin")
    ap.add_argument("--far", type=float, default=1e-3,
                    help="global false-alarm probability of the histogram")
    ap.add_argument("--merge-gap", type=float, default=None,
                    help="merge windows closer than this (s); default 3 hist bins")
    ap.add_argument("--fa-mode", choices=["robust", "theory"], default="robust",
                    help="false-alarm prob. per point for the histogram: robust = "
                         "max(Poisson value, rate observed outside the windows), "
                         "theory = exact Poisson value only")
    ap.add_argument("--n-iter", type=int, default=6)
    ap.add_argument("--t90-frac", type=float, default=0.90,
                    help="fraction of the excess photons for T90 (0.5 = T50) [0.9]")
    ap.add_argument("--t90-margin", type=float, default=0.5,
                    help="T90 integration interval = trigger window widened by this "
                         "fraction of its duration on each side [0.5]")
    ap.add_argument("--table-dir", default=None,
                    help="use gmin_gmax(Ksigma).txt tables (N<=100) instead of "
                         "the exact intervals")
    ap.add_argument("--energy-column", default=None)
    ap.add_argument("--min-dt", type=float, default=None)
    ap.add_argument("--gap-gti", type=float, default=None)
    ap.add_argument("--outdir", default="products_v3/trigger")
    ap.add_argument("--plot-format", default="png", help="png, pdf, ...")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args(argv)

    if args.table_dir:
        tr.load_tables(args.table_dir)

    t0 = args.t0
    try:
        t0 = float(t0)
    except ValueError:
        pass
    ev, _ = load_events(args.files, t0=t0, energy_column=args.energy_column,
                        min_dt=args.min_dt, gap_gti=args.gap_gti)
    energy = "all energies"
    if args.band:
        band = parse_band(args.band)
        ev = ev.select(band.mask(ev))
        energy = band.label
    t = np.sort(ev.time)
    if args.tmin is not None:
        t = t[t >= args.tmin]
    if args.tmax is not None:
        t = t[t <= args.tmax]
    if t.size < 100:
        sys.exit(f"Only {t.size} events selected")
    gti = np.array(ev.gti, float).reshape(-1, 2)
    gti[:, 0] = np.maximum(gti[:, 0], t[0])
    gti[:, 1] = np.minimum(gti[:, 1], t[-1])
    gti = gti[gti[:, 1] > gti[:, 0]]
    obj = os.path.splitext(os.path.basename(args.files[0]))[0]
    meta = dict(object=obj, detector=ev.label, energy=energy,
                has_trig=ev.trigger_time is not None and abs(ev.trigger_time) < 1e-9)
    print(f"\n{obj} ({ev.label}): {t.size} events, {energy}, "
          f"t = [{t[0]:.2f}, {t[-1]:.2f}] s from t0 = {ev.t0:.6f}")

    def ask(nopt):
        if args.yes or not sys.stdin.isatty():
            return nopt
        ans = input(f"\nRecommended N = {nopt}. Enter to accept, or type another N: ").strip()
        return int(ans) if ans else nopt

    res = tr.find_burst(
        t, gti, sigma=args.sigma, N=args.N, dt_def=args.dt_def,
        bkg_intervals=tr.parse_intervals(args.bkg_intervals), bkg_deg=args.bkg_deg,
        bkg_bin=args.bkg_bin, bkg_pad=args.bkg_pad, hist_bin=args.hist_bin,
        far=args.far, merge_gap=args.merge_gap, fa_mode=args.fa_mode,
        n_iter=args.n_iter, N_grid=[int(x) for x in args.N_grid.split(",")],
        nopt_frac=args.nopt_frac, choose_N=ask)
    lc, bkg, hist, windows = res["lc"], res["bkg"], res["hist"], res["windows"]
    scan, Nopt, N, width = res["scan"], res["Nopt"], res["N"], res["hist_bin"]
    args.hist_bin_used = width

    # report
    em, ep = lc["eps"]
    p_emp = res["p_emp"]
    print(f"\nN = {N}, {args.sigma:g} sigma: eps- = {em:.4f}, eps+ = {ep:.4f}")
    print(f"False-alarm prob. per point: theory {lc['p_fa']:.2e}, "
          f"observed outside the window {p_emp:.2e}")
    print(f"Histogram bin {width:.4g} s, FA prob per point used "
          f"{hist['p_point']:.2e} ({args.fa_mode}), per-bin {hist['p_bin']:.2e}")
    if windows:
        print("\nBurst window(s):")
        for i, w in enumerate(windows):
            print(f"  #{i+1}: T_start = {w['tstart']:9.3f} s, "
                  f"T_stop = {w['tstop']:9.3f} s, duration = {w['duration']:8.3f} s,"
                  f" {w['n_sig']} sig. points, excess ~ {w['excess']:.0f} ph")
        T1 = min(w["tstart"] for w in windows)
        T2 = max(w["tstop"] for w in windows)
        print(f"  Global: [{T1:.3f}, {T2:.3f}] s, {T2 - T1:.3f} s")
        t90 = tr.t90_from_trigger(t, bkg, windows, frac=args.t90_frac,
                                  margin=args.t90_margin)
        if t90:
            k = int(round(100 * args.t90_frac))
            print(f"\nT{k} = {t90['t90']:.3f} +- {t90['err_t90']:.3f} s:  "
                  f"T{k}_start = {t90['t_start']:.3f} +- {t90['err_start']:.3f} s, "
                  f"T{k}_stop = {t90['t_stop']:.3f} +- {t90['err_stop']:.3f} s  "
                  f"({t90['total']:.0f} excess photons)")
    else:
        t90 = None
        print("\nNo burst detected.")

    os.makedirs(args.outdir, exist_ok=True)
    tag = f"{obj}_N{N}_{args.sigma:g}sigma"
    out_png = os.path.join(args.outdir, f"{tag}.{args.plot_format}")
    out_txt = os.path.join(args.outdir, tag + "_lc.txt")
    out_win = os.path.join(args.outdir, tag + "_windows.txt")
    np.savetxt(out_txt, np.column_stack([
        lc["tc"], lc["start"], lc["stop"], lc["rate"], lc["rlo"], lc["rhi"],
        lc["bkg"], lc["excess"].astype(int)]),
        header=(f"{obj} N={N} sigma={args.sigma:g} t0={ev.t0}\n"
                "t_bary  t_start  t_stop  rate  rate_lo  rate_hi  bkg  excess"),
        fmt="%.6f %.6f %.6f %.4f %.4f %.4f %.4f %d")
    with open(out_win, "w") as f:
        f.write(f"# {obj} N={N} sigma={args.sigma:g} t0={ev.t0}\n"
                "# tstart tstop duration n_sig excess_ph\n")
        for w in windows:
            f.write(f"{w['tstart']:.6f} {w['tstop']:.6f} {w['duration']:.6f} "
                    f"{w['n_sig']} {w['excess']:.1f}\n")
        if t90:
            f.write(f"# T{int(round(100 * args.t90_frac))}: start stop duration "
                    "err_start err_stop err_duration\n"
                    f"# {t90['t_start']:.6f} {t90['t_stop']:.6f} {t90['t90']:.6f} "
                    f"{t90['err_start']:.6f} {t90['err_stop']:.6f} {t90['err_t90']:.6f}\n")
    tr.make_plot(lc, bkg, hist, windows, scan, Nopt, args, meta, out_png)
    print(f"\nSaved: {out_png}\n       {out_txt}\n       {out_win}")
    return windows, t90


if __name__ == "__main__":
    main()
