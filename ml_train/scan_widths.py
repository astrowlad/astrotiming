#!/usr/bin/env python3
"""
For each analysis: mean CCF of disjoint halves at the hand-chosen N and resolution,
and sigma of the Gaussian fit (centre 0) as a function of the fit width (log grid).
Used to study the rule fit width ~ k * sigma(fit width).
Usage: python scan_widths.py data/dataset.csv -o data/scan.npz --jobs 4
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from delays.ccf import fit_lag  # noqa: E402
from delays.learned_features import MAX_GRID, _split_ccf  # noqa: E402


def one(r):
    t = pd.read_csv(r["photon_file"], header=None, comment="#", sep=r"\s+", usecols=[0]).iloc[:, 0].to_numpy(float)
    rel = t - r["t_det"]
    t = np.sort(rel[(rel >= r["t_start"]) & (rel <= r["t_end"])])
    core = (r["t90_start"], r["t90_end"])
    t90 = core[1] - core[0]
    res = max(r["res"], (r["t_end"] - r["t_start"]) / MAX_GRID)
    lags, c, _ = _split_ccf(t, r["t_start"], r["t_end"], core, int(r["nbin"]), res, 8,
                            np.random.default_rng(1))
    sel = np.abs(lags) <= t90
    lags, c = lags[sel], c[sel]
    fws = np.logspace(np.log10(3 * res), np.log10(t90), 40)
    sig = np.array([fit_lag(lags, c, 0.0, w, res)[1] for w in fws])
    return r["key"], fws, sig, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("-o", "--out", default="data/scan.npz")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    d = pd.read_csv(a.dataset)
    d = d[d.status == "ok"]
    out = {}
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(one, r) for r in d.to_dict("records")]
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                k, fws, sig, res = fu.result()
                out[f"fw_{k}"], out[f"sig_{k}"], out[f"res_{k}"] = fws, sig, res
            except Exception as e:
                print("error", e)
            print(f"[{i}/{len(futs)}]", flush=True)
    np.savez(a.out, **out)


if __name__ == "__main__":
    main()
