#!/usr/bin/env python3
"""
Training set of the SHORT-GRB model of --fit learned, from a batch analysed by hand with
run_batch.py (--fit manual --nbin manual): for every burst, the chosen N and fit width
(<batch>/manual_params/<burst>.json) and the features of its photons
(delays.learned_features), computed on the same photons and windows as the analysis:
 * "ref_": at reference settings (N = 10, res = T90/2000), to learn N;
 * "usr_": at the chosen N and resolution, to learn the fit width.
Same columns as build_dataset.py, so train.py works on it.

Usage: python build_short_dataset.py <batch folder> -o data/dataset_short.csv --jobs 6
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from delays.learned_features import burst_features  # noqa: E402


def one(args):
    burst, run_info, params = args
    import run_delays
    from delays.pipeline import run
    with open(run_info) as f:
        opts = json.load(f)["options"]
    opts = dict(opts, _return_tasks=True, manual_params=None, manual_only=False, plots="none")
    try:
        tasks = run(opts)
    except SystemExit as exc:
        return dict(grb=burst, status=f"error: {exc}")
    with open(params) as f:
        chosen = json.load(f)
    rows = []
    for t, e in zip(tasks, chosen):
        inp = t[0]
        nbin, fw = e.get("nbin_a"), e.get("fit_width")
        res = inp.res or opts.get("res")
        if nbin is None or fw is None or res is None:
            rows.append(dict(grb=burst, status="missing nbin / fit width / res"))
            continue
        t90 = inp.core_stop - inp.core_start
        r = dict(grb=burst, det=0, status="ok", fw_full=False, nbin=int(nbin), res=float(res),
                 fit_amp=float(fw), t90=t90)
        f_ref = burst_features(inp.toa_a, inp.start, inp.stop, inp.core_start, inp.core_stop,
                               nbin=10, res=t90 / 2000, seed=0)
        f_usr = burst_features(inp.toa_a, inp.start, inp.stop, inp.core_start, inp.core_stop,
                               nbin=int(nbin), res=float(res), seed=0)
        r.update({"ref_" + k: v for k, v in f_ref.items()})
        r.update({"usr_" + k: v for k, v in f_usr.items()})
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("batch", help="run_batch.py folder with manual_params/ and batch_log.txt")
    ap.add_argument("-o", "--out", default=os.path.join(os.path.dirname(__file__), "data", "dataset_short.csv"))
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    a.batch, a.out = os.path.abspath(a.batch), os.path.abspath(a.out)
    os.chdir(ROOT)
    todo = []
    for line in open(os.path.join(a.batch, "batch_log.txt")):
        burst, status, outdir = line.rstrip("\n").split("\t")[:3]
        params = os.path.join(a.batch, "manual_params", burst + ".json")
        info = os.path.join(outdir, "run_info.json")
        if status == "ok" and os.path.isfile(params) and os.path.isfile(info):
            todo.append((burst, info, params))
    print(f"{len(todo)} bursts")
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(one, todo):
            rows += r if isinstance(r, list) else [r]
    d = pd.DataFrame(rows)
    d.to_csv(a.out, index=False)
    print(f"{(d['status'] == 'ok').sum()}/{len(d)} ok -> {a.out}")


if __name__ == "__main__":
    main()
