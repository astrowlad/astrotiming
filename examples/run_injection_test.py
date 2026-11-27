#!/usr/bin/env python3
"""
Injected-lag test on GRB 140508A (Fermi/GBM n10).

Known delays are added to the photons of one band (tests/inject_delay.py); the lag between
that band and a soft band is then measured on the original file and on every injected file.
The recovered lag is the measured lag minus the intrinsic one (the lag of the original file),
and must match the injected delay within its error.

Usage (from the repository root):
    python3 examples/run_injection_test.py                       # 0.05 0.1 0.2 0.5 s
    python3 examples/run_injection_test.py --delays 0.02 1 --nsim 250
"""
import argparse
import csv
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EVT = os.path.join(HERE, "data", "GRB140508A_GBM", "glg_tte_n10_bn140508128_v00_trim.fit")
CFG = os.path.join(HERE, "configs", "GRB140508A_GBM.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--delays", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.5], help="injected delays [s]")
    ap.add_argument("--band-a", default="100-1000keV", help="band that receives the delay")
    ap.add_argument("--band-b", default="10-50keV", help="reference band")
    ap.add_argument("--nbin", type=int, default=60)
    ap.add_argument("--res", type=float, default=0.001)
    ap.add_argument("--nsim", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--outdir", default=os.path.join("products_v3", "injection_test"))
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    runs = [("original", 0.0, EVT)]
    for d in a.delays:
        f = os.path.join(a.outdir, f"GRB140508A_n10_inj{d:g}s.fit")
        subprocess.run([sys.executable, os.path.join(ROOT, "tests", "inject_delay.py"), EVT, f,
                        "--band", a.band_a, "--delay", str(d)], check=True)
        runs.append((f"injected {d:g} s", d, f))

    common = ["--config", CFG, "--mode", "simple", "--band-a", a.band_a, "--band-b", a.band_b,
              "--nbin", str(a.nbin), "--res", str(a.res), "--nsim", str(a.nsim), "--seed", str(a.seed)]
    t0 = time.time()
    print(f"\n[injection test] {len(runs)} analyses in parallel ({a.nsim} realizations each)...", flush=True)
    procs = []
    for name, d, f in runs:
        out = os.path.join(a.outdir, f"lag_{d:g}s")
        log = open(out + ".log", "w")
        procs.append((name, d, out, subprocess.Popen(
            [sys.executable, os.path.join(ROOT, "run_delays.py"), *common, "--files-a", f, "--outdir", out],
            stdout=log, stderr=subprocess.STDOUT)))
    res = []
    for name, d, out, p in procs:
        if p.wait() != 0:
            sys.exit(f"{name}: run failed, see {out}.log")
        with open(os.path.join(out, "lags.csv")) as fh:
            r = next(csv.DictReader(fh))
        res.append((name, d, float(r["lag"]), float(r["lag_err"])))

    lag0, err0 = res[0][2], res[0][3]
    print(f"\n{a.band_a} vs {a.band_b}   (lag > 0: {a.band_a} lags)   done in {time.time() - t0:.0f} s")
    print(f"{'':18s} {'measured lag [s]':>20s} {'recovered [s]':>16s} {'injected [s]':>13s} {'diff/err':>9s}")
    rows = []
    for name, d, lag, err in res:
        rec = lag - lag0
        line = f"{name:18s} {lag:+9.4f} +- {err:.4f}"
        if d:
            z = (rec - d) / err
            line += f" {rec:+16.4f} {d:13.4f} {z:+9.2f}"
            rows.append((d, rec, err))
        print(line)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        d, rec, err = map(np.array, zip(*rows))
        fig, ax = plt.subplots(figsize=(5, 4.2))
        x = np.linspace(0, d.max() * 1.1, 2)
        ax.plot(x, x, color="0.6", lw=1, label="recovered = injected")
        ax.errorbar(d, rec, yerr=err, fmt="o", color="C3", capsize=3, label="GRB 140508A, GBM n10")
        ax.set_xlabel("injected delay [s]")
        ax.set_ylabel("recovered delay [s]  (measured − intrinsic)")
        ax.set_title(f"{a.band_a} delayed, vs {a.band_b}", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        png = os.path.join(a.outdir, "injection_test.png")
        fig.savefig(png, dpi=130)
        print(f"\nplot -> {png}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
