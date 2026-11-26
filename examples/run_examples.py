#!/usr/bin/env python3
"""
Run the auto-correlation analysis on the 3 example GRBs and compare with the
hand-made analyses of the GRB library (reference.json).

Usage (from the repository root):
    python3 examples/run_examples.py                 # all, --fit learned
    python3 examples/run_examples.py --fit ml --nsim 100
    python3 examples/run_examples.py --only GRB140508A_GBM GRB110112A_INTEGRAL
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "..", "run_delays.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", default="learned", choices=["learned", "ml", "auto", "manual", "maximum"])
    ap.add_argument("--nsim", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--outdir", default=os.path.join("products_v3", "examples"))
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    ref = {r["name"]: r for r in json.load(open(os.path.join(HERE, "reference.json")))}
    cfgs = sorted(glob.glob(os.path.join(HERE, "configs", "*.json")))
    if a.only:
        cfgs = [c for c in cfgs if os.path.splitext(os.path.basename(c))[0] in a.only]
    rows = []
    t_all = time.time()
    for i, c in enumerate(cfgs, 1):
        name = os.path.splitext(os.path.basename(c))[0]
        out = os.path.join(a.outdir, f"{name}_{a.fit}")
        print(f"\n=== [{i}/{len(cfgs)}] {name}  ({ref[name]['instrument']}, {ref[name]['note']})", flush=True)
        cmd = [sys.executable, RUN, "--config", c, "--fit", a.fit, "--nsim", str(a.nsim),
               "--seed", str(a.seed), "--outdir", out]
        r = subprocess.run(cmd)
        if r.returncode != 0:
            rows.append(dict(name=name, status=f"failed ({r.returncode})"))
            continue
        with open(os.path.join(out, "lags.csv")) as f:
            res = next(csv.DictReader(f))
        rows.append(dict(name=name, status=res.get("status"), nbin=res.get("nbin_a"), res=res.get("res"),
                         fit_width=res.get("fit_width"), lag=res.get("lag"), lag_err=res.get("lag_err"),
                         sigma=res.get("var_peak"), s_lo=res.get("var_err_lo"), s_hi=res.get("var_err_hi")))

    def g(v, fmt="{:.3g}"):
        try:
            return fmt.format(float(v))
        except (TypeError, ValueError):
            return "-"

    print(f"\n{'':22s} {'this run (--fit ' + a.fit + ')':>58s}   |  {'hand-made analysis':>34s}")
    print(f"{'GRB':22s} {'N':>5s} {'res':>7s} {'fit w':>7s} {'lag +- err':>18s} {'sigma_CCF (-/+)':>22s}"
          f"   | {'N':>5s} {'res':>7s} {'fit w':>7s} {'sigma_CCF':>9s} {'lag std':>8s}")
    for r in rows:
        f = ref[r["name"]]
        if not r["status"] or r["status"].startswith("failed"):
            print(f"{r['name']:22s} {r['status']}")
            continue
        print(f"{r['name']:22s} {g(r['nbin'], '{:.0f}'):>5s} {g(r['res']):>7s} {g(r['fit_width']):>7s} "
              f"{g(r['lag']) + ' +- ' + g(r['lag_err']):>18s} "
              f"{g(r['sigma']) + ' (-' + g(r['s_lo']) + '/+' + g(r['s_hi']) + ')':>22s}   | "
              f"{g(f['nbin'], '{:.0f}'):>5s} {g(f['res']):>7s} {g(f['fit_width']):>7s} "
              f"{g(f['sigma_ccf']):>9s} {g(f['lag_std']):>8s}")
    print(f"\ndone in {time.time() - t_all:.0f} s; results in {a.outdir}/")


if __name__ == "__main__":
    main()
