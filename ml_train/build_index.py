#!/usr/bin/env python3
"""
Index of the hand-tuned MDP auto-correlation analyses of the GRB library.

For each `*_MDP_autodelay*.txt` (and its `*_MDP_variability*.txt`) it reads the
choices made by hand (window T_start/T_end, CCF resolution, fit width, N photons
per bin, detector, energy band) and the results (mu_MC, sigma_MC of the lags,
MC sigma_CCF values). `no_sim_split` analyses are NOT used; `archive`,
`old_version` and `all_results` folders are skipped; when an analysis exists in
several versions (`_1`, ...) the most recent file is kept.

fit width = 999 means "the whole CCF, from one end to the other". The Gaussian
centre is always 0 for these analyses.

Usage:  python build_index.py ROOT1 [ROOT2 ...] -o index.csv
"""
import argparse
import csv
import glob
import os
import re

import numpy as np

SKIP_DIRS = ("archive", "old_version", "all_results", "all_posters")
NAME_RE = re.compile(r"^(?P<inst>[A-Za-z\-]+?)(?P<tag>.*?)_(?P<nmc>\d+)MC_E=(?P<emin>[\d.]+)-(?P<emax>[\d.]+)"
                     r"_n(?P<det>\d+)_Tburst=(?P<tburst>[\d.]+)s_fw=(?P<fw>[\d.eE+-]+)_MDP_autodelay(?P<ver>_\d+)?\.txt$")


def header(path):
    h = {}
    with open(path, errors="ignore") as f:
        for line in f:
            if not line.startswith("#"):
                break
            s = line[1:].strip()
            for key, pat in [("n_burst", r"Number of photons observed.*?:\s*([\d.eE+-]+)"),
                             ("avg_flux", r"Average flux.*?:\s*([\d.eE+-]+)"),
                             ("avg_var", r"Average variability:\s*([\d.eE+-]+)"),
                             ("t_det", r"T_detection\(MET\)=\s*([\d.eE+-]+)"),
                             ("t_start", r"T_start=\s*([\d.eE+-]+)"),
                             ("t_end", r"T_end=\s*([\d.eE+-]+)"),
                             ("res", r"CCF campionation=\s*([\d.eE+-]+)"),
                             ("fit_amp", r"Fit amplitude=\s*([\d.eE+-]+)"),
                             ("nbin", r"Variable bin size=\s*([\d.eE+-]+)"),
                             ("mu_mc", r"mu_\{MC\}\$=\s*([\d.eE+-]+)"),
                             ("sigma_mc", r"sigma_\{MC\}\$=\s*([\d.eE+-]+)")]:
                m = re.search(pat, s)
                if m and key not in h:
                    h[key] = float(m.group(1))
    return h


def values(path):
    v = []
    with open(path, errors="ignore") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            try:
                v.append(float(line.split()[0]))
            except ValueError:
                pass
    v = np.asarray(v)
    return v[np.isfinite(v) & (np.abs(v) < 900)]       # 999 = failed realisation


def grb_params(d):
    """GRB_parameter.txt: column names from its header (two formats exist)."""
    p = os.path.join(d, "GRB_parameter.txt")
    if not os.path.exists(p):
        return {}
    names, row = None, None
    for line in open(p, errors="ignore"):
        if line.startswith("#"):
            names = line[1:].split()
        elif line.strip():
            row = line.split()
    if not names or not row:
        return {}
    v = dict(zip(names, row))
    conv = dict(T_start="par_t_start", T_end="par_t_end", T_90_start="t90_start",
                T_90_end="t90_end", BKG="bkg")
    out = {}
    for k, new in conv.items():
        try:
            out[new] = float(v[k])
        except (KeyError, ValueError):
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("-o", "--out", default="index.csv")
    a = ap.parse_args()
    rows = {}
    for root in a.roots:
        for f in glob.glob(os.path.join(root, "bn*", "Monte_Carlo_lag_analysis", "*_MDP_autodelay*.txt")):
            if any(s in f.split(os.sep) for s in SKIP_DIRS):
                continue
            m = NAME_RE.match(os.path.basename(f))
            if not m:
                print("skip (name):", f)
                continue
            d = os.path.dirname(os.path.dirname(f))
            g = m.groupdict()
            key = (os.path.basename(d)[:11], g["emin"], g["emax"], g["det"])
            mt = os.path.getmtime(f)
            if key in rows and rows[key]["mtime"] >= mt:
                continue
            h = header(f)
            vf = f.replace("_MDP_autodelay", "_MDP_variability")
            lags = values(f)
            sig = values(vf) if os.path.exists(vf) else np.array([])
            sig = sig[sig > 0]
            inst = g["inst"] + (g["tag"] if g["inst"] in ("HXMTHEB",) else "")
            fw = float(g["fw"])
            r = dict(grb=os.path.basename(d)[:11], folder=d, file=f, mtime=mt,
                     instrument=re.match(r"(GBM|HXMT|IBAS|FERMI|RHESSI|[A-Za-z]+)", os.path.basename(f)).group(1), det=int(g["det"]),
                     emin=float(g["emin"]), emax=float(g["emax"]), n_mc=int(g["nmc"]),
                     tburst=float(g["tburst"]), fw=fw, fw_full=fw >= 999,
                     **h, **grb_params(d),
                     n_lags=lags.size, lag_mean=float(np.mean(lags)) if lags.size else np.nan,
                     lag_std=float(np.std(lags, ddof=1)) if lags.size > 1 else np.nan,
                     n_sig=sig.size, sig_median=float(np.median(sig)) if sig.size else np.nan,
                     sig_p16=float(np.percentile(sig, 16)) if sig.size else np.nan,
                     sig_p84=float(np.percentile(sig, 84)) if sig.size else np.nan)
            rows[key] = r
    rows = sorted(rows.values(), key=lambda r: (r["grb"], r["det"], r["emin"]))
    fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 999)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} analyses -> {a.out}")


if __name__ == "__main__":
    main()
