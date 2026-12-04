#!/usr/bin/env python3
"""
run_delays.py — estimate time lags between energy bands from FITS event files.

Examples (run from the root of the repository, on the example data in examples/)
--------
# Auto-correlation of a GBM burst; N, resolution and fit width from the learned model
python3 run_delays.py --config examples/configs/GRB140508A_GBM.json --fit learned

# Lag between a hard and a soft band of the same detector
python3 run_delays.py --config examples/configs/GRB140508A_GBM.json --mode simple \
    --band-a 100-1000keV --band-b 10-50keV --nbin 60 --res 0.001

# Parameters chosen by hand on a preview (N, fit width, core window)
python3 run_delays.py --config examples/configs/GRB090510A_GBM.json \
    --nbin manual --fit manual --tstart manual --tstop manual --res 0.001

# Time-resolved lag and 2D lag map (energy x time)
python3 run_delays.py --config examples/configs/GRB210112A_HXMT.json --mode energy-time \
    --bands 20-50 50-100 100-250 --ref-range 20-250keV --tstep 6 --nbin 250 --res 0.001

# Your own files: a GBM burst (T90 from the catalogue) or a persistent source
python3 run_delays.py --files-a glg_tte_n1_bn090902462_v00.fit --mode autocorr --band-a 10-1000keV
python3 run_delays.py --files-a pn_evt.fits --source persistent --mode energy \
    --bands 0.3-0.7 0.7-1.2 1.2-2 2-4 4-10 --region-xy 25000,25000,600 --res 5

Many bursts at once: run_batch.py. Burst detection and window: run_trigger.py.

Parameters can also be given in a JSON file (--config file.json), using the
same keys as the options (dashes -> underscores). Command-line options take
precedence.

Convention: lag > 0 means band A lags behind B.
For each Monte Carlo realization both the lag (centre of the Gaussian fitted to the
CCF) and its width sigma_CCF (variability) are saved.
"""

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from delays.pipeline import run  # noqa: E402


def _floats(n):
    def conv(s):
        v = [float(x) for x in re.split(r"[,\s]+", s.strip()) if x]
        if len(v) != n:
            raise argparse.ArgumentTypeError(f"{n} comma-separated numbers required")
        return v
    return conv


def t90_from_catalog(path, grb):
    """Read T90 from GRB_params_data.txt ('|'-separated format of the original script).

    `grb` may be 'bn121011469', 'GRB121011469', '121011469' or a unique prefix
    such as '090902' (LAT file names carry only the date)."""
    c = _catalog_row(path, grb)
    t90, t90_err, t90_start = float(c[5]), float(c[6]), float(c[7])
    return c[1], t90_start, t90_start + t90, t90_err


def trigger_from_catalog(path, grb):
    """Fermi/GBM trigger time (UTC, ISO) of `grb` from GRB_params_data.txt."""
    c = _catalog_row(path, grb)
    return c[1], c[4].replace(" ", "T")


def _catalog_row(path, grb):
    key = re.sub(r"^(bn|GRB)", "", grb.strip())
    rows = []
    with open(path) as f:
        for line in f:
            c = [x.strip() for x in line.split("|")]
            if len(c) > 7 and c[1].startswith("GRB") and c[1][3:].startswith(key):
                rows.append(c)
    exact = [c for c in rows if c[1][3:] == key]
    rows = exact or rows
    if len({c[1] for c in rows}) == 1:      # the same burst listed twice in the catalogue
        rows = rows[:1]
    if not rows:
        raise ValueError(f"{grb} not found in {path}")
    if len(rows) > 1:
        raise ValueError(f"{grb} is ambiguous in {path}: "
                         + ", ".join(c[1] for c in rows) + " (use --grb with the full name)")
    return rows[0]


def resolve_t0(opts):
    """Instruments without TRIGTIME (e.g. GRID): if --t0 is auto and a GRB is named (--grb)
    or found in the file names, t0 = Fermi/GBM trigger time from the catalogue, so that the
    catalogue T90 (relative to that trigger) applies. --t0 also accepts an ISO UTC date."""
    if opts.get("t0") not in (None, "auto") or opts.get("source", "transient") != "transient":
        return
    from delays.io import find_trigger
    files = list(opts.get("files_a") or []) + list(opts.get("files_b") or [])
    if find_trigger(opts["files_a"], list(opts.get("t0_file") or []) + list(opts.get("files_b") or [])) is not None:
        return
    grb = opts.get("grb") or grb_name_from_files(files)
    cat = opts.get("t90_catalog") or find_catalog(files)
    if not grb or not cat:
        return
    try:
        name, iso = trigger_from_catalog(cat, grb)
    except ValueError:
        return
    opts["t0"] = iso
    opts.setdefault("object_name", name)
    print(f"[delays] no TRIGTIME in the files: t0 = {name} trigger {iso} UTC from {cat}")


def grb_name_from_files(paths):
    """GRB name from the OBJECT keyword or from 'bnYYMMDDfff' in the file names."""
    for path in paths:
        try:
            from astropy.io import fits
            obj = str(fits.getheader(path, 0).get("OBJECT", ""))
            m = re.search(r"GRB\s*(\d{9})", obj)
            if m:
                return m.group(1)
        except Exception:
            pass
    for path in paths:
        m = re.search(r"bn(\d{6,9})", os.path.basename(path))
        if m:
            return m.group(1)
    return None


def _series_label(path, common):
    """Short name of a series for the output folder: its sub-folder (GBM, BAT, ...), or the
    file name prefix when the file sits directly in the common folder."""
    d = os.path.dirname(os.path.abspath(path))
    if d != common:
        return os.path.basename(d)
    return os.path.splitext(os.path.basename(path))[0].split("_")[0]


DATA_ROOTS = ("grb_data", "data")


def default_outdir(opts):
    """products_v3/<data folder>/<object>/<analysis>: the data folder mirrors where the files
    sit below GRB_data/ (or data/), e.g. GRB_data/my_sample/x.evt -> products_v3/my_sample/;
    the object is the GRB (GRBYYMMDDx) or the file name; the analysis is mode + bands
    (+ --tag). The same command always writes to the same folder."""
    files = [os.path.abspath(f) for f in list(opts.get("files_a") or []) + list(opts.get("files_b") or [])]
    common = os.path.commonpath([os.path.dirname(f) for f in files])
    parts = common.split(os.sep)
    idx = [i for i, d in enumerate(parts) if d.lower() in DATA_ROOTS]
    group = os.path.join(*parts[idx[-1] + 1:]) if idx and idx[-1] + 1 < len(parts) else \
        ("" if idx else os.path.basename(common))
    grb = opts.get("object_name") or opts.get("grb") or grb_name_from_files(files)
    if grb and opts.get("source", "transient") == "transient":
        obj = grb if str(grb).upper().startswith("GRB") else f"GRB{grb}"
    else:
        obj = os.path.splitext(os.path.basename(files[0]))[0]
    mode = opts.get("mode", "simple")
    clean = lambda b: str(b).replace(" ", "").replace("/", "-")
    if mode in ("simple", "time", "autocorr") and opts.get("band_a"):
        bands = clean(opts["band_a"])
        if mode != "autocorr" and opts.get("band_b"):
            bands += "_vs_" + clean(opts["band_b"])
        run = f"{mode}_{bands}"
    else:
        run = mode
    if opts.get("files_b") and mode != "autocorr":     # two detectors: name them by their folders
        da, db = (_series_label(opts["files_a"][0], common), _series_label(opts["files_b"][0], common))
        if da != db:
            run = f"{da}_vs_{db}_{run}"
    if (opts.get("t90_source") or "catalog") == "trigger":
        run += "_t90trigger" if (opts.get("trigger_core") or "t90") == "t90" else "_trigwindow"
    if opts.get("core_manual"):
        run += "_coremanual"
    if opts.get("t90_widen"):
        run += "_t90widen"
    if opts.get("nbin_scan"):
        run += "_nbinscan"
    if opts.get("tag"):
        run += f"_{opts['tag']}"
    if group and (obj.upper().replace("GRB", "")[:6] in os.path.basename(group).upper()
                  or re.match(r"GRB\d{6}", os.path.basename(group).upper())):
        obj = ""                                    # folder already named after the object
    return os.path.join("products_v3", group, obj, run)


def find_catalog(paths):
    """Look for GRB_params_data.txt next to the data, in the cwd, then use the copy shipped
    with the package (delays/data/GRB_params_data.txt, Fermi/GBM burst catalogue)."""
    here = os.path.dirname(os.path.abspath(__file__))
    dirs = [os.path.dirname(os.path.abspath(p)) for p in paths]
    dirs += [os.path.dirname(d) for d in dirs] + [os.getcwd(), here, os.path.join(here, "delays", "data")]
    for d in dict.fromkeys(dirs):
        f = os.path.join(d, "GRB_params_data.txt")
        if os.path.isfile(f):
            return f
    return None


def resolve_t90(opts):
    """Fill --tstart/--tstop of a transient from the T90 catalogue when not given."""
    if opts.get("source", "transient") != "transient":
        return
    if opts.get("tstart") is not None and opts.get("tstop") is not None:
        return
    files = list(opts.get("files_a") or []) + list(opts.get("files_b") or [])
    if (opts.get("t90_source") or "catalog") == "trigger":
        from delays.pipeline import trigger_t90
        grb = opts.get("grb") or grb_name_from_files(files)
        if grb:
            opts.setdefault("object_name", grb if str(grb).upper().startswith("GRB") else f"GRB{grb}")
        trigger_t90(opts)
        return
    grb = opts.get("grb") or grb_name_from_files(files)
    cat = opts.get("t90_catalog") or find_catalog(files)
    if (not grb or not cat) and opts.get("core_manual"):
        print("[delays] no catalogue T90: the core window is chosen on the light curve")
        return
    if not grb or not cat:
        sys.exit("A transient requires --tstart and --tstop (e.g. the T90), or a T90 "
                 "catalogue: " + ("GRB name not found in the file headers/names, use --grb"
                              if not grb else "GRB_params_data.txt not found, use --t90-catalog"))
    try:
        name, s, e, err = t90_from_catalog(cat, grb)
    except ValueError as exc:
        if opts.get("core_manual"):
            print(f"[delays] {exc}: the core window is chosen on the light curve")
            return
        sys.exit(f"{exc}: give --tstart and --tstop by hand")
    opts.setdefault("object_name", name)
    opts.update(t90_catalog_start=s, t90_catalog_stop=e, t90_catalog_err=err)
    if opts.get("t90_widen"):          # T90 widened by half its error on each side
        s, e = s - 0.5 * err, e + 0.5 * err
        print(f"[delays] --t90-widen: T90 interval widened by T90_error/2 = {0.5 * err:.4g} s on each side")
    if opts.get("tstart") is None:
        opts["tstart"] = s
    if opts.get("tstop") is None:
        opts["tstop"] = e
    print(f"[delays] {name}: T90 = {opts['t90_catalog_stop'] - opts['t90_catalog_start']:.4g} +- {err:.3g} s from {cat}")
    print(f"[delays] core window [{opts['tstart']:.6g}, {opts['tstop']:.6g}] s")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("data")
    g.add_argument("--config", help="JSON file with the options")
    g.add_argument("--files-a", nargs="+", help="event files of series A (several files are merged, e.g. several NaI)")
    g.add_argument("--files-b", nargs="+", help="event files of series B (default: same as A)")
    g.add_argument("--t0", default=None,
                   help="reference time: auto (TRIGTIME; without it, the catalogue trigger of --grb; "
                        "else GTI start), trigger, tstart, numeric MET, or UTC date "
                        "(e.g. 2023-07-03T22:53:07.384)")
    g.add_argument("--t0-file", nargs="+",
                   help="file(s) to take TRIGTIME from (e.g. GBM for HXMT), converted via MJDREF")
    g.add_argument("--energy-column", help="force the energy column")
    g.add_argument("--pi-gain", type=float, help="keV per PI channel (instruments not in the table)")
    g.add_argument("--pi-offset", type=float, help="keV offset of the PI calibration")
    g.add_argument("--region", type=_floats(3), help="RA,DEC,R [deg] (LAT/LLE)")
    g.add_argument("--region-xy", type=_floats(3), help="X,Y,R [pixel] (XMM, NuSTAR, ...)")
    g.add_argument("--min-dt", type=float, help="drop events closer than min-dt s to the previous one")
    g.add_argument("--shift-b", type=float,
                   help="move series B earlier by this many seconds before the analysis and add it "
                        "back to the lags (detectors on spacecraft far apart, delays of hundreds of seconds): give the "
                        "expected t_B - t_A, the CCF then measures only the residual")
    g.add_argument("--binned", choices=["a", "b", "ab"],
                   help="series given as binned light curves in ASCII (time, counts[, width]); "
                        "FITS light curves (TIME + COUNTS/RATE, e.g. INTEGRAL SPI-ACS) are "
                        "recognised automatically. Bins are turned into pseudo-photons")
    g.add_argument("--timepixr", type=float,
                   help="binned curves: position of TIME in the bin (0 = start, 0.5 = centre); "
                        "default from the header (TIMEPIXR), else 0")
    g.add_argument("--gap-gti", type=float,
                   help="remove from the GTIs the gaps between events longer than this (s), e.g. "
                        "lost telemetry packets (default: 0.5 for HERMES, off otherwise; 0 = off)")
    g.add_argument("--spike-filter", choices=["auto", "on", "off"],
                   help="files with several readout channels (EVENTS0..n): remove noise bursts "
                        "confined to one channel (auto: on for GRID)")

    g = p.add_argument_group("analysis")
    g.add_argument("--mode", choices=["simple", "energy", "time", "energy-time", "autocorr"],
                   help="simple: one lag between --band-a and --band-b; energy: lag of each of --bands against a "
                        "reference; time: lag in --tstep slices; energy-time: both (2D map); autocorr: "
                        "auto-calibration, the photons of one band split at random into two independent "
                        "halves (lag ~ 0, sigma_CCF = variability; also tells whether a structure is real)")
    g.add_argument("--source", choices=["transient", "persistent"])
    g.add_argument("--band-a", help="band A, e.g. 100-900keV (simple/time modes)")
    g.add_argument("--band-b", help="band B")
    g.add_argument("--bands", nargs="+", help="bands for the lag-energy spectrum")
    g.add_argument("--ref-band", help="reference band, 'complement' (default), or 'same': each band "
                                       "of A against the same band of B (spatial delays vs energy)")
    g.add_argument("--ref-range", help="total range for the complementary reference")
    g.add_argument("--allow-overlap", action="store_true",
                   help="do not exclude the band from the reference when they overlap")
    g.add_argument("--energy-unit", default=None, help="default unit of the bands (keV)")

    g = p.add_argument_group("time windows (s, relative to t0)")
    g.add_argument("--tstart", type=_float_or_manual,
                   help="core start (default for GRBs: T90 start from the catalogue); 'manual': chosen on "
                        "a light-curve preview, starting from the catalogue (or trigger) T90")
    g.add_argument("--tstop", type=_float_or_manual,
                   help="core end (default for GRBs: T90 end from the catalogue); 'manual': as --tstart")
    g.add_argument("--t90-catalog", help="T90 catalogue (default: GRB_params_data.txt next to the data or in the cwd, else the copy shipped in delays/data/)")
    g.add_argument("--grb", help="GRB name in the catalogue (default: from OBJECT or bnYYMMDDfff in the file names)")
    g.add_argument("--t90-source", choices=["catalog", "trigger"],
                   help="where the core window of a transient comes from when --tstart/--tstop are not "
                        "given: catalog (default, Fermi/GBM T90) or trigger = burst trigger on the "
                        "adaptive light curve of A (delays/trigger.py) and T90 from its background-"
                        "subtracted cumulative counts")
    g.add_argument("--trigger-sigma", type=float, help="--t90-source trigger: significance level [3]")
    g.add_argument("--trigger-n", type=int, help="--t90-source trigger: photons per bin [optimal N]")
    g.add_argument("--trigger-band", help="--t90-source trigger: energy band of A for the trigger "
                                          "and the T90, e.g. 50-300keV [all energies]")
    g.add_argument("--trigger-frac", type=float,
                   help="--t90-source trigger: fluence fraction, 0.9 = T90, 0.5 = T50 [0.9]")
    g.add_argument("--trigger-margin", type=float,
                   help="--t90-source trigger: the cumulative counts are integrated over the trigger "
                        "window widened by this fraction of its duration on each side [0.5]")
    g.add_argument("--trigger-core", choices=["t90", "window"],
                   help="--t90-source trigger: core = [T90 start, T90 stop] (default) or the whole "
                        "trigger window (first start to last stop)")
    g.add_argument("--trigger-bkg-intervals",
                   help='--t90-source trigger: background intervals "a:b,c:d" (s) [automatic]')
    g.add_argument("--trigger-verbose", action="store_true", default=None,
                   help="--t90-source trigger: print the N scan and the iterations")
    g.add_argument("--t90-widen", action="store_true",
                   help="core window = T90 widened by T90_error/2 on each side: "
                        "[t90_start - err/2, t90_stop + err/2] (with --t90-source trigger: "
                        "half the start/stop errors)")
    g.add_argument("--bkg-offsets", help="report: background intervals [core_start - B, core_start - A] and "
                   "[core_stop + A, core_stop + B], given as A,B in s (default 2,25)")
    g.add_argument("--tstep", type=float, help="duration of the sub-windows (lag vs time)")
    g.add_argument("--pad-factor", type=float, help="padding = pad_factor * T before and after (default 1)")
    g.add_argument("--no-gti", dest="use_gti", action="store_false", default=None,
                   help="persistent sources: one window over the whole observation (or "
                        "[--tstart, --tstop]); the gaps between GTIs are filled with simulated "
                        "background at the mean rate")
    g.add_argument("--gti-bkg", action="store_true", default=None,
                   help="persistent sources: add simulated background T before and T after each window")
    g.add_argument("--min-gti", type=float, help="drop GTIs shorter than this (s)")
    g.add_argument("--min-frac", type=float, help="drop the last chunk if < min_frac*Tstep (0.5)")
    g.add_argument("--bkg-rate-a", type=float, help="background rate used for filling (A)")
    g.add_argument("--bkg-rate-b", type=float, help="background rate used for filling (B)")

    g = p.add_argument_group("light curves, CCF and Monte Carlo")
    g.add_argument("--nbin", type=_int_or_manual,
                   help="photons per bin (both series); 'manual': chosen for each analysis on a preview")
    g.add_argument("--nbin-a", type=_int_or_manual, help="photons per bin of series A only")
    g.add_argument("--nbin-b", type=_int_or_manual, help="photons per bin of series B only")
    g.add_argument("--nbin-scan", metavar="N1,N2,...",
                   help="repeat the analysis with these photons per bin (sub-folders nbin_<N>, same seed) "
                        "and test whether sigma_CCF reaches a plateau where the bins are shorter than "
                        "sigma_CCF/2 (nbin_scan.txt/.csv/.png)")
    g.add_argument("--nbin-snr", type=float, metavar="K",
                   help="photons per bin from the significance of one bin: N = ceil((K/f)^2), f = net/gross "
                        "fraction in the core (background fit of the report); the finest binning with "
                        "every bin at K sigma. Per series and band; not with --nbin")
    g.add_argument("--res", type=_float_or_manual,
                   help="CCF sampling step (s); 'manual': chosen for each analysis on a preview")
    g.add_argument("--ccf", choices=["auto", "classic", "pearson"],
                   help="auto: classic for transients, pearson for persistent sources")
    g.add_argument("--max-lag", type=float, help="maximum lag searched (default: window duration)")
    g.add_argument("--fit", choices=["auto", "ml", "manual", "maximum", "learned"],
                   help="default: ml if A and B are the same band (autocorr, spatial), auto otherwise; "
                        "manual = preview plot and parameters entered from the keyboard; "
                        "learned = N, resolution and fit width predicted by the model trained on "
                        "hand-tuned GRB auto-correlations (autocorr only)")
    g.add_argument("--learned-model", choices=["auto", "short", "long", "all"],
                   help="--fit learned: model trained on the short GRBs analysed by hand, on the long ones "
                        "(T90 >= 2 s), or on the whole library; auto (default): short if catalogue T90 < 2 s")
    g.add_argument("--variability", action="store_true", default=None,
                   help="also estimate sigma_CCF and the minimum time scale between different "
                        "bands (by default only when A and B are the same band)")
    g.add_argument("--ccf-smooth", type=float,
                   help="CCF smoothing scale (s) for ML peak recognition [automatic]")
    g.add_argument("--manual-params", metavar="FILE",
                   help="manual parameters (--fit/--nbin/--nbin-a/--nbin-b/--res/--sigma-width/--tstart/--tstop manual): if FILE "
                        "exists, read the chosen values of every analysis from it (no question); otherwise ask "
                        "them and save them to FILE")
    g.add_argument("--manual-only", action="store_true",
                   help="manual parameters: only choose them (and save them with --manual-params), do not run")
    g.add_argument("--center-fit", type=float,
                   help="--fit manual: centre of the fit window (s); always 0 in auto-correlations")
    g.add_argument("--fit-width", type=float,
                   help="--fit manual: half-width of the fit window (s); with it no question is asked")
    g.add_argument("--procedure", choices=["auto", "MDP", "DP"],
                   help="Monte Carlo: MDP = random disjoint halves of the photons, DP = photons simulated "
                        "from the adaptive light curves; auto = MDP with more than 9 photons per series")
    g.add_argument("--nsim", type=int, help="Monte Carlo realizations (default 1000)")
    g.add_argument("--n-pilot", type=int, help="realizations used to set the fit window")
    g.add_argument("--sigma-width", type=_float_or_manual, metavar="K",
                   help="fit sigma_CCF in its own window, half-width K x sigma of the Gaussian fitted "
                        "to the mean CCF (iterated); the lag keeps the --fit window. "
                        "Not given: sigma_CCF from the lag window")
    g.add_argument("--sigma-boot", type=int, metavar="B",
                   help="with --sigma-width: bootstrap resamplings (over the MC realizations) of the width "
                        "of their mean CCF (Monte Carlo noise of sigma_mean_ccf only: the realizations share the photons)")
    g.add_argument("--sigma-pboot", type=int, metavar="B",
                   help="with --sigma-width: statistical error of the width of the mean CCF from B photon "
                        "half-samples (half of the photons without replacement, N halved)")
    g.add_argument("--sigma-pboot-splits", type=int, metavar="M",
                   help="realizations averaged in each half-sample (default: --n-pilot)")
    g.add_argument("--ks-p", type=float,
                   help="MC lag and sigma_CCF distributions: a Gaussian (symmetric for the lags, asymmetric "
                        "for sigma_CCF) is first fitted to ALL "
                        "the values and accepted if the Kolmogorov-Smirnov p-value > KS_P (default 0.01); "
                        "only if rejected, the dominant histogram bin is used")
    g.add_argument("--sigma-dist", choices=["splitnormal", "splitconst", "logsplit"],
                   help="fit of the Monte Carlo sigma_CCF distribution: splitnormal = asymmetric Gaussian "
                        "of all the values, or of the main histogram population if the KS test rejects it (default); splitconst = asymmetric Gaussian + "
                        "constant, unbinned maximum likelihood on all values in [res, fit half-width]; logsplit = asymmetric "
                        "Gaussian of log(sigma_CCF) (long right tail), same KS rule, sigma_CCF = exp(peak)")
    g.add_argument("--seed", type=int, help="random seed (same seed = identical results)")

    g = p.add_argument_group("output")
    g.add_argument("--outdir", help="output directory (default: products_v3/<data folder>/<object>/<mode_bands>)")
    g.add_argument("--tag", help="suffix appended to the default output folder, to keep variants of the same analysis")
    g.add_argument("--plots", choices=["auto", "all", "summary"],
                   help="auto: per-pair plots only if <= 30 analyses")
    g.add_argument("--jobs", type=int, help="parallel processes")
    return p


DEFAULTS = dict(t0="auto", mode="simple", source="transient", ref_band="complement",
                energy_unit="keV", pad_factor=1.0, use_gti=True, gti_bkg=False, min_gti=0.0,
                min_frac=0.5, ccf="auto", fit=None, procedure="auto", nsim=1000,
                plots="auto", jobs=1)


def _config_path(v, cfg_dir):
    """Paths in a JSON config are taken relative to the config file (if not found from the cwd)."""
    if isinstance(v, (list, tuple)):
        return [_config_path(x, cfg_dir) for x in v]
    if os.path.isabs(v) or os.path.exists(v):
        return v
    return os.path.normpath(os.path.join(cfg_dir, v))


def _int_or_manual(x):
    return "manual" if str(x).lower() == "manual" else int(x)


def _float_or_manual(x):
    return "manual" if str(x).lower() == "manual" else float(x)


def main(argv=None):
    args = build_parser().parse_args(argv)
    opts = dict(DEFAULTS)
    if args.config:
        with open(args.config) as f:
            cfg = {k.replace("-", "_"): v for k, v in json.load(f).items()}
        cfg_dir = os.path.dirname(os.path.abspath(args.config))
        for key in ("files_a", "files_b", "t90_catalog"):   # relative paths: from the config file
            if cfg.get(key):
                cfg[key] = _config_path(cfg[key], cfg_dir)
        opts.update(cfg)
    opts.update({k: v for k, v in vars(args).items() if v is not None and k != "config"})
    if not opts.get("files_a"):
        sys.exit("Specify at least --files-a")
    # options given as "manual": chosen for each analysis on a preview (delays/interactive.py)
    opts["manual_keys"] = [k for k in ("nbin", "nbin_a", "nbin_b", "res", "sigma_width") if opts.get(k) == "manual"]
    if opts["manual_keys"] and (opts.get("nbin_scan") or opts.get("nbin_snr")):
        sys.exit("manual parameters cannot be combined with --nbin-scan / --nbin-snr")
    for k in opts["manual_keys"]:
        opts[k] = None
    # --tstart/--tstop manual: core window chosen on a light curve, starting from the T90
    opts["core_manual"] = [k for k in ("tstart", "tstop") if opts.get(k) == "manual"]
    if opts["core_manual"]:
        if opts.get("source", "transient") != "transient":
            sys.exit("--tstart/--tstop manual: transients only")
        if opts.get("nbin_scan"):
            sys.exit("--tstart/--tstop manual cannot be combined with --nbin-scan")
        for k in opts["core_manual"]:
            opts[k] = None
    if opts.get("nbin_snr") and any(opts.get(k) for k in ("nbin", "nbin_a", "nbin_b")):
        sys.exit("--nbin-snr chooses N itself: do not give --nbin/--nbin-a/--nbin-b with it")
    if opts.get("nbin_scan") and not opts.get("sigma_width"):
        sys.exit("--nbin-scan uses the widths of the mean CCF: give --sigma-width K")
    if opts.get("nbin_scan") and any(opts.get(k) for k in ("nbin", "nbin_a", "nbin_b", "nbin_snr")):
        sys.exit("--nbin-scan sets N itself: do not give --nbin/--nbin-a/--nbin-b/--nbin-snr with it")
    t0 = opts.get("t0")
    try:
        opts["t0"] = float(t0)
    except (TypeError, ValueError):
        pass
    resolve_t0(opts)
    resolve_t90(opts)
    if not opts.get("object_name") and opts.get("source", "transient") == "transient":
        grb = opts.get("grb") or grb_name_from_files(list(opts["files_a"]) + list(opts.get("files_b") or []))
        if grb:
            opts["object_name"] = grb if str(grb).upper().startswith("GRB") else f"GRB{grb}"
    if not opts.get("outdir"):
        opts["outdir"] = default_outdir(opts)
    if opts.get("nbin_scan"):
        from delays.nbinscan import run_scan
        run_scan(opts, run)
        return
    run(opts)


if __name__ == "__main__":
    main()
