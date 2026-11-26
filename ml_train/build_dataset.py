#!/usr/bin/env python3
"""
Training set: for each analysis of index.csv, features computed
 * "ref_": at reference settings (N = 10 photons/bin, res = T90/2000), to learn N and res;
 * "usr_": at the N and res chosen by hand, to learn the fit width.

Usage: python build_dataset.py data/index.csv -o data/dataset.csv --jobs 4
"""
import argparse
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from delays.learned_features import burst_features  # noqa: E402


def photon_file(r):
    fs = glob.glob(os.path.join(r["folder"], "energy_sliced_counts", f"*_n{int(r['det'])}.txt"))
    for f in fs:
        inner = os.path.basename(f).split("(")[1].split(")")[0]
        lo, hi = (float(x) for x in inner.split("-"))
        if abs(lo - r["emin"]) < 1e-6 and abs(hi - r["emax"]) < 1e-6:
            return f
    return fs[0] if len(fs) == 1 else None


def one(r):
    t0 = time.time()
    f = photon_file(r)
    if f is None:
        return dict(key=r["key"], status="no_photon_file")
    # the "splitted..._t0=abs" halves are in the time system of the FITS files (the one
    # used by the package); some full lists are shifted by +0.5 s, so the union of the
    # two halves is used when available
    stem = f[:-4]
    halves = sorted(glob.glob(glob.escape(stem) + "_splitted[01]_t0=abs.txt"))
    srcs = halves if len(halves) == 2 else [f]
    t = np.concatenate([pd.read_csv(x, header=None, comment="#", sep=r"\s+", usecols=[0])
                        .iloc[:, 0].to_numpy(float) for x in srcs])
    rel = t - r["t_det"]
    win = (rel >= r["t_start"]) & (rel <= r["t_end"])
    if win.sum() < 20 and np.ptp(t) < 1.0:
        # INTEGRAL/IBAS lists are in days (IJD): window given in seconds of the day
        rel = (t - np.floor(t.min())) * 86400.0
        win = (rel >= r["t_start"]) & (rel <= r["t_end"])
    t = rel
    if win.sum() < 20:
        return dict(key=r["key"], status="photons_not_in_window")
    t = t[win]
    frac = 1.0
    if "0.5n" in os.path.basename(r["folder"]):
        # "0.5n..." analyses were made with half of the photons (random 50%)
        frac = 0.5
        t = np.sort(t[np.random.default_rng(int(r["key"])).random(t.size) < 0.5])
    out = dict(key=r["key"], status="ok", photon_file=f, from_halves=len(srcs) == 2,
               n_check=int(t.size), photon_frac=frac)
    core = (r["t90_start"], r["t90_end"])
    ref = burst_features(t, r["t_start"], r["t_end"], *core, nbin=10,
                         res=(core[1] - core[0]) / 2000)
    usr = burst_features(t, r["t_start"], r["t_end"], *core, nbin=int(r["nbin"]), res=r["res"])
    out.update({f"ref_{k}": v for k, v in ref.items()})
    out.update({f"usr_{k}": v for k, v in usr.items()})
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index")
    ap.add_argument("-o", "--out", default="data/dataset.csv")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--match", help="only analyses whose folder contains this string")
    a = ap.parse_args()
    idx = pd.read_csv(a.index)
    idx["key"] = np.arange(len(idx))
    if a.match:
        idx = idx[idx["folder"].str.contains(a.match, regex=False)]
    rows = idx.to_dict("records")[: a.limit]
    res = []
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(one, r): r for r in rows}
        for i, fu in enumerate(as_completed(futs), 1):
            r = futs[fu]
            try:
                o = fu.result()
            except Exception as e:      # keep going, report it
                o = dict(key=r["key"], status=f"error: {e}")
            res.append(o)
            if i % 10 == 0:                 # partial save
                idx.merge(pd.DataFrame(res), on="key", how="left").to_csv(a.out + ".partial", index=False)
            el = time.time() - t0
            print(f"[{i}/{len(rows)}] {r['grb']} n{int(r['det'])} {o['status']} "
                  f"({o.get('seconds', '-')} s)  elapsed {el:.0f} s, ~{el / i * (len(rows) - i):.0f} s left",
                  flush=True)
    feat = pd.DataFrame(res)
    data = idx.merge(feat, on="key", how="left")
    data.to_csv(a.out, index=False)
    print(f"{(data.status == 'ok').sum()}/{len(data)} ok -> {a.out}")


if __name__ == "__main__":
    main()
