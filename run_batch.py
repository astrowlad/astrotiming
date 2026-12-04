#!/usr/bin/env python3
"""
run_batch.py — run run_delays.py on every burst folder of a directory and collect the reports.

    python3 run_batch.py FOLDER [batch options] [any run_delays.py options]

    python3 run_batch.py examples/data --only GRB140508A_GBM GRB090510A_GBM \
        --mode autocorr --band-a 10-900keV --fit learned --jobs 2

Every option that is not a batch option is passed unchanged to run_delays.py for each burst;
what you do not give keeps the default of run_delays.py. The files (--files-a) are set by the
batch: every sub-folder with event files (glg_tte_*, *.evt, *.fit[s]) is one burst, and all its
event files are merged (e.g. several NaI).

Batch options: --jobs N (bursts in parallel), --only NAME ... (some bursts), --collect-only
(only rebuild the table from existing runs), --outdir D.

Manual parameters (--nbin/--nbin-a/--nbin-b/--res/--sigma-width/--tstart/--tstop manual,
--fit manual without --fit-width): first, one burst at a time in this terminal, you enter them and see the preview of
what they lead to (saved as images in the run folder, manual_preview/) until you answer "yes";
they are saved in <batch folder>/manual_params/<burst>.json (Ctrl+C and re-run to continue,
delete a file to choose that burst again). Then all the analyses run in parallel.

The runs of one batch get a --tag made of the options given (unless you give --tag or
--outdir yourself), so batches with different settings never overwrite each other. Collected in
products_v3/<folder>/_batch_<options>/:
  batch_summary.csv   one row per burst (all the numbers of the report)
  batch_log.txt       status of every burst; logs/<burst>.log the full output of each run
"""

import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
PATTERNS = ("glg_tte_*.fit*", "*.evt", "*.evt.gz", "*.fits", "*.fit")


def burst_files(d):
    for p in PATTERNS:
        f = sorted(glob.glob(os.path.join(d, p)))
        if f:
            return f
    return []


NAMED = ("--mode", "--band-a", "--band-b", "--t90-widen")   # already in the run folder name


def options_tag(opts):
    """Short tag from the run_delays.py options (without those already in the run folder name)."""
    out, skip = [], False
    for k, x in enumerate(opts):
        if skip:
            skip = False
            continue
        if x in NAMED:
            skip = x != "--t90-widen"
            continue
        out.append(x.lstrip("-") if x.startswith("--") else x)
    return re.sub(r"[^A-Za-z0-9.+-]+", "_", "-".join(out)).strip("_")


def manual_wanted(opts):
    """Options given as "manual" (--nbin/--nbin-a/--nbin-b/--res/--sigma-width/--tstart/--tstop manual, or --fit manual
    without --fit-width): they are chosen one burst at a time first."""
    def val(name):
        v = next((opts[k + 1] for k, x in enumerate(opts[:-1]) if x == name), None)
        return v or next((x.split("=", 1)[1] for x in opts if x.startswith(name + "=")), None)
    if any((val(o) or "").lower() == "manual" for o in ("--nbin", "--nbin-a", "--nbin-b", "--res", "--sigma-width",
                                                          "--tstart", "--tstop")):
        return True
    return val("--fit") == "manual" and val("--fit-width") is None


def choose_params(dirs, opts, windir):
    """Phase 1: for every burst, run_delays.py in this terminal asks the manual parameters and shows
    the preview of what they lead to, until you answer "yes"; saved to windir/<burst>.json.
    Bursts with a saved file are skipped (re-run the batch to continue after Ctrl+C)."""
    os.makedirs(windir, exist_ok=True)
    todo = [d for d in dirs if not os.path.isfile(os.path.join(windir, os.path.basename(os.path.normpath(d)) + ".json"))]
    print(f"[batch] manual parameters: choose them for {len(todo)} bursts "
          f"({len(dirs) - len(todo)} already chosen in {windir}); then the analyses run by themselves")
    for i, d in enumerate(todo, 1):
        name = os.path.basename(os.path.normpath(d))
        f = os.path.join(windir, name + ".json")
        print(f"\n[batch] ===== {i}/{len(todo)}  {name} =====", flush=True)
        cmd = [sys.executable, os.path.join(ROOT, "run_delays.py"), "--files-a", *burst_files(d), *opts,
               "--manual-params", f, "--manual-only"]
        try:
            p = subprocess.run(cmd, cwd=os.getcwd())
        except KeyboardInterrupt:
            raise SystemExit(f"\n[batch] stopped: the parameters chosen so far are in {windir}; "
                             "run the same command again to continue")
        if p.returncode != 0 or not os.path.isfile(f):
            print(f"[batch] {name}: no parameters saved (code {p.returncode}), it will be skipped")


def run_one(d, opts, logdir, windir=None):
    files = burst_files(d)
    name = os.path.basename(os.path.normpath(d))
    if not files:
        return dict(burst=name, status="no event files")
    if windir:
        wf = os.path.join(windir, name + ".json")
        if not os.path.isfile(wf):
            return dict(burst=name, status="no manual parameters")
        opts = opts + ["--manual-params", wf]
    cmd = [sys.executable, os.path.join(ROOT, "run_delays.py"), "--files-a", *files, *opts]
    t = time.time()
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, cwd=os.getcwd())
    log = p.stdout + p.stderr
    with open(os.path.join(logdir, name + ".log"), "w") as f:
        f.write(" ".join(cmd) + "\n\n" + log)
    m = re.findall(r"done in (?:[\d.]+ s|scan) -> (.+)$", log, flags=re.M)
    out = m[-1].strip() if m else None   # last one: with --nbin-scan the scan folder
    rep = os.path.join(out, "report.json") if out else None
    st = "ok" if p.returncode == 0 and rep and os.path.isfile(rep) else f"failed (code {p.returncode})"
    print(f"  {name}: {st}  ({time.time() - t:.0f} s)", flush=True)
    return dict(burst=name, status=st, outdir=out, report=rep if st == "ok" else None,
                error=None if st == "ok" else log.strip().splitlines()[-1:])


def row_of(burst, rep):
    s = rep["series"][0]
    lag = rep["lags"][0] if rep["lags"] else {}
    cat = rep.get("catalogue") or {}
    return dict(
        burst=burst, object=rep.get("object"), t0_met=rep.get("t0_met"),
        t90=(cat.get("t90_catalog_stop") or np.nan) - (cat.get("t90_catalog_start") or np.nan),
        t90_err=cat.get("t90_catalog_err"), t90_start=cat.get("t90_catalog_start"),
        t90_widen=cat.get("t90_widen"), core_start=rep["core"][0], core_stop=rep["core"][1],
        band=s.get("band"), n_core=s.get("n_core"), gross_rate=s.get("gross_rate"),
        bkg_rate=s.get("bkg_rate"), bkg_rate_err=s.get("bkg_rate_err"),
        net_counts=s.get("net_counts"), net_counts_err=s.get("net_counts_err"),
        net_rate=s.get("net_rate"), net_rate_err=s.get("net_rate_err"), snr=s.get("snr"),
        lag=lag.get("lag"), lag_err=lag.get("lag_err"), lag_err_lo=lag.get("lag_err_lo"),
        lag_err_hi=lag.get("lag_err_hi"), lag_estimator=lag.get("mc_estimator"),
        lag_ks_p=lag.get("mc_ks_p_all"), lag_data=lag.get("lag_data"),
        sigma_ccf=lag.get("var_peak"), sigma_ccf_err_lo=lag.get("var_err_lo"),
        sigma_ccf_err_hi=lag.get("var_err_hi"), sigma_ccf_estimator=lag.get("var_estimator"),
        sigma_ccf_ks_p=lag.get("var_ks_p_all"),
        sigma_ccf_mean=lag.get("var_mean"), sigma_ccf_median=lag.get("var_median"),
        sigma_ccf_frac_resolved=lag.get("var_frac_resolved"), sigma_ccf_data=lag.get("ccf_sigma_data"),
        sigma_fit_k=lag.get("sigma_fit_k"), sigma_fit_width=lag.get("sigma_fit_width"),
        sigma_ref_ccf=lag.get("sigma_ref_ccf"), sigma_peak_frac=lag.get("var_peak_frac"), sigma_const_frac=lag.get("var2_frac"),
        nbin_snr_k=lag.get("nbin_snr_k"), f_net=lag.get("f_net_a"), nbin_wanted=lag.get("nbin_snr_wanted_a"),
        dt_bin=lag.get("dt_bin_a"), nbin_snr_ok=lag.get("nbin_snr_ok"),
        scan_nbins=lag.get("scan_nbins"), scan_status=lag.get("scan_status"), scan_sigma=lag.get("scan_sigma"),
        scan_sigma_err=lag.get("scan_sigma_err"), scan_sigma_stat=lag.get("scan_sigma_stat"),
        sigma_pboot_err=lag.get("sigma_pboot_err"), scan_n_resolved=lag.get("scan_n_resolved"),
        scan_scales=lag.get("scan_scales"),
        sigma_mean_ccf=lag.get("sigma_mean_ccf"), sigma_mean_ccf_err=lag.get("sigma_mean_ccf_err"),
        sigma_mean_scales=lag.get("sigma_mean_scales"),
        t_var_min=lag.get("t_var_a"), nbin=lag.get("nbin_a"), res=lag.get("res"),
        fit=lag.get("fit"), fit_width=lag.get("fit_width"), ccf=lag.get("ccf_method"),
        procedure=lag.get("procedure"), mc_n=lag.get("mc_n"), lag_status=lag.get("status"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="directory with one sub-folder per burst")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="bursts in parallel")
    ap.add_argument("--only", nargs="+", help="only these burst folders (names)")
    ap.add_argument("--collect-only", action="store_true", help="do not run, only collect the existing reports")
    ap.add_argument("--outdir", dest="batch_outdir", help="folder of the batch table")
    a, opts = ap.parse_known_args()
    if any(o in ("--files-a", "--files-b") for o in opts):
        raise SystemExit("--files-a/--files-b are set by the batch (one sub-folder = one burst)")

    dirs = sorted(d for d in glob.glob(os.path.join(a.folder, "*")) if os.path.isdir(d) and burst_files(d))
    if a.only:
        dirs = [d for d in dirs if os.path.basename(d) in a.only]
    full = re.sub(r"[^A-Za-z0-9.+-]+", "_", "-".join(o.lstrip("-") for o in opts)).strip("_") or "defaults"
    tag = options_tag(opts)
    if tag and not any(o in ("--tag", "--outdir") for o in opts):
        opts = opts + ["--tag", tag]
    rel = os.path.relpath(os.path.abspath(a.folder), os.path.join(os.getcwd(), "GRB_data")) \
        if os.path.abspath(a.folder).startswith(os.path.join(os.getcwd(), "GRB_data")) else os.path.basename(os.path.normpath(a.folder))
    outdir = a.batch_outdir or os.path.join("products_v3", rel, "_batch_" + full[:120])
    logdir = os.path.join(outdir, "logs")
    os.makedirs(logdir, exist_ok=True)
    print(f"[batch] {len(dirs)} bursts in {a.folder}; run_delays.py options: {' '.join(opts) or '(defaults)'}; "
          f"{a.jobs} in parallel -> {outdir}")

    t0 = time.time()
    if a.collect_only:
        res = []
        for d in dirs:
            name = os.path.basename(d)
            log = os.path.join(logdir, name + ".log")
            m = re.findall(r"done in (?:[\d.]+ s|scan) -> (.+)$", open(log).read(), flags=re.M) \
                if os.path.isfile(log) else None
            rep = os.path.join(m[-1].strip(), "report.json") if m else None
            res.append(dict(burst=name, status="ok" if rep and os.path.isfile(rep) else "missing", report=rep))
    else:
        windir = os.path.join(outdir, "manual_params") if manual_wanted(opts) else None
        if windir:
            choose_params(dirs, opts, windir)
            print(f"\n[batch] all parameters chosen: analyses running, {a.jobs} in parallel", flush=True)
            t0 = time.time()
        with ThreadPoolExecutor(a.jobs) as ex:
            res = list(ex.map(lambda d: run_one(d, opts, logdir, windir), dirs))

    rows = []
    with open(os.path.join(outdir, "batch_log.txt"), "w") as f:
        for r in res:
            f.write(f"{r['burst']}\t{r['status']}\t{r.get('outdir') or ''}\t{r.get('error') or ''}\n")
            if r.get("report"):
                rep = json.load(open(r["report"]))
                rows.append(row_of(r["burst"], rep))
    if rows:
        with open(os.path.join(outdir, "batch_summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    nok = sum(r["status"] == "ok" for r in res)
    print(f"\n[batch] {nok}/{len(res)} bursts analysed in {time.time() - t0:.0f} s")
    print(f"[batch] -> {outdir}/batch_summary.csv, batch_log.txt")


if __name__ == "__main__":
    main()
