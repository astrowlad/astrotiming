#!/usr/bin/env python3
"""
run_delays.py — estimate time lags between energy bands from FITS event files.

Examples
--------
# GRB: single lag between two GBM bands (T90 from 0 to 5.6 s, T before and T after)
python run_delays.py --files-a glg_tte_n0_bn160509374_v00.fit \
    --source transient --tstart 0 --tstop 5.6 --mode simple \
    --band-a 100-900keV --band-b 10-50keV --outdir products_v3/GRB160509

# GRB: LAT vs GBM, time-resolved lag with 1 s windows
python run_delays.py --files-a LAT_EV.fits --files-b glg_tte_n0.fit \
    --source transient --tstart 0 --tstop 10 --tstep 1 --mode time \
    --band-a 100-1000MeV --band-b 10-900keV

# Autocorrelation (formerly ToAs_autocab): time-resolved sigma_CCF variability
python run_delays.py --files-a glg_tte_n0.fit --mode autocorr --band-a 8-900keV \
    --source transient --tstart 0 --tstop 10 --tstep 2

# Persistent source (XMM): lag-energy within the GTIs
python run_delays.py --files-a pn_evt.fits --source persistent --mode energy \
    --bands 0.3-0.7 0.7-1.2 1.2-2 2-4 4-10 --ref-band complement \
    --region-xy 25000,25000,600 --res 1

# Persistent: lag(E, t) with 5 ks chunks within the GTIs, background before/after
python run_delays.py --files-a ni_cl.evt --source persistent --mode energy-time \
    --bands 0.5-1 1-2 2-5 --tstep 5000 --gti-bkg

Parameters can also be given in a JSON file (--config file.json), using the
same keys as the options (dashes -> underscores). Command-line options take
precedence.

Convention: lag > 0 means band A lags behind B.
In every mode, for each Monte Carlo realization both the lag (centre of the
Gaussian fit to the CCF) and its width sigma_CCF (variability) are saved, as in
the original _autodelay / _variability files.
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


DATA_ROOTS = ("grb_data", "data")


def default_outdir(opts):
    """products_v3/<data folder>/<object>/<analysis>: the data folder mirrors where the files
    sit below GRB_data/ (or data/), e.g. GRB_data/autocab/x.evt -> products_v3/autocab/;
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
        da = os.path.basename(os.path.dirname(os.path.abspath(opts["files_a"][0])))
        db = os.path.basename(os.path.dirname(os.path.abspath(opts["files_b"][0])))
        if da != db:
            run = f"{da}_vs_{db}_{run}"
    if opts.get("tag"):
        run += f"_{opts['tag']}"
    if group and obj.upper().replace("GRB", "")[:6] in os.path.basename(group).upper():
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
    grb = opts.get("grb") or grb_name_from_files(files)
    cat = opts.get("t90_catalog") or find_catalog(files)
    if not grb or not cat:
        sys.exit("A transient requires --tstart and --tstop (e.g. the T90), or a T90 "
                 "catalogue: " + ("GRB name not found in the file headers/names, use --grb"
                              if not grb else "GRB_params_data.txt not found, use --t90-catalog"))
    try:
        name, s, e, err = t90_from_catalog(cat, grb)
    except ValueError as exc:
        sys.exit(f"{exc}: give --tstart and --tstop by hand")
    opts.setdefault("object_name", name)
    if opts.get("tstart") is None:
        opts["tstart"] = s
    if opts.get("tstop") is None:
        opts["tstop"] = e
    print(f"[delays] {name}: T90 = {e - s:.4g} +- {err:.3g} s from {cat}")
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
                   help="autocorr: a single band split into two halves (formerly ToAs_autocab)")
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
    g.add_argument("--tstart", type=float, help="core start (default for GRBs: T90 start from the catalogue)")
    g.add_argument("--tstop", type=float, help="core end (default for GRBs: T90 end from the catalogue)")
    g.add_argument("--t90-catalog", help="T90 catalogue (default: GRB_params_data.txt next to the data or in the cwd, else the copy shipped in delays/data/)")
    g.add_argument("--grb", help="GRB name in the catalogue (default: from OBJECT or bnYYMMDDfff in the file names)")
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
    g.add_argument("--nbin", type=int, help="photons per bin (both series)")
    g.add_argument("--nbin-a", type=int)
    g.add_argument("--nbin-b", type=int)
    g.add_argument("--res", type=float, help="CCF sampling step (s)")
    g.add_argument("--ccf", choices=["auto", "classic", "pearson"],
                   help="auto: classic for transients, pearson for persistent sources")
    g.add_argument("--max-lag", type=float, help="maximum lag searched (default: window duration)")
    g.add_argument("--fit", choices=["auto", "ml", "manual", "maximum", "learned"],
                   help="default: ml if A and B are the same band (autocorr, spatial), auto otherwise; "
                        "manual = preview plot and parameters entered from the keyboard; "
                        "learned = N, resolution and fit width predicted by the model trained on "
                        "hand-tuned GRB auto-correlations (autocorr only)")
    g.add_argument("--variability", action="store_true", default=None,
                   help="also estimate sigma_CCF and the minimum time scale between different "
                        "bands (by default only when A and B are the same band)")
    g.add_argument("--ccf-smooth", type=float,
                   help="CCF smoothing scale (s) for ML peak recognition [automatic]")
    g.add_argument("--center-fit", type=float)
    g.add_argument("--fit-width", type=float)
    g.add_argument("--procedure", choices=["auto", "MDP", "DP"])
    g.add_argument("--nsim", type=int, help="Monte Carlo realizations (default 1000)")
    g.add_argument("--n-pilot", type=int, help="realizations used to set the fit window")
    g.add_argument("--seed", type=int)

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
    t0 = opts.get("t0")
    try:
        opts["t0"] = float(t0)
    except (TypeError, ValueError):
        pass
    resolve_t0(opts)
    resolve_t90(opts)
    if not opts.get("outdir"):
        opts["outdir"] = default_outdir(opts)
    run(opts)


if __name__ == "__main__":
    main()
