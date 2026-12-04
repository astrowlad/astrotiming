"""
Scan of the photons per bin (--nbin-scan N1,N2,...): sigma_CCF as a function of the binning.

The analysis is repeated with each N (sub-folders nbin_<N>/, same seed). A bin of N photons
lasts on average dt = N / r (2 N / r in the halves of an MDP split, r = gross rate in the
core). If the CCF width is set by the burst, sigma_CCF does not change while the bins are
shorter than it (plateau); if it is set by the binning, sigma_CCF grows with dt.

The quantity scanned is the width of the MEAN CCF of all Monte Carlo realizations
(sigma_mean_ccf: narrowest self-consistent width >= 2 dt, bootstrap error; needs
--sigma-width and --sigma-boot), much more stable than the peak of the distribution of the
widths of single realizations (also listed, for reference).

Criterion (per band pair):
  * resolved points: sigma >= 2 dt (at least two bins per sigma);
  * plateau: >= 2 resolved points whose sigma_CCF agree (chi2 of a constant, p >= 0.01):
    sigma_CCF = weighted mean of the resolved points;
  * no plateau: resolved points that disagree: value of the smallest N, flagged;
  * upper limit: no resolved point: sigma_CCF < value of the smallest N (the true time
    scale is not larger than the width measured with the finest binning).
"""

import csv
import json
import os

import numpy as np
from scipy.stats import chi2


def _err(r):
    lo, hi = r.get("sigma_mean_ccf_err_lo"), r.get("sigma_mean_ccf_err_hi")
    vals = [float(x) for x in (lo, hi) if x is not None and np.isfinite(float(x))]
    return float(np.mean(vals)) if vals else np.nan


def classify(points, tol=0.15):
    """
    Stable widths of the mean CCF across the binnings.

    points: list of dict(N, dt, widths="w1;w2;...") (all self-consistent widths >= 2 dt of
    each run). All widths are grouped in log: consecutive values within `tol` (15%) form a
    group. A group with widths from at least two different N is a STABLE scale of the burst
    (it does not follow the binning): value = median of its widths, error = their standard
    deviation (half range for two values). A width found with one N only is not confirmed.

    status: plateau (>= 1 stable scale; sigma_CCF = the narrowest stable scale),
            unstable (widths but none confirmed by two N), upper_limit (no width >= 2 bins).
    """
    ws = []
    for p in points:
        for x in str(p.get("widths") or "").split(";"):
            try:
                v = float(x)
            except ValueError:
                continue
            if np.isfinite(v) and v > 0:
                ws.append((v, p["N"]))
    out = dict(scan_status="upper_limit", scan_sigma=np.nan, scan_sigma_err=np.nan, scan_sigma_stat=np.nan,
               scan_n_resolved=0, scan_scales="", scan_p_const=np.nan)
    if not ws:
        return out
    ws.sort()
    groups, cur = [], [ws[0]]
    for w in ws[1:]:
        if np.log(w[0] / cur[-1][0]) <= np.log(1 + tol):
            cur.append(w)
        else:
            groups.append(cur)
            cur = [w]
    groups.append(cur)
    stable = []
    for g in groups:
        vals = np.array([v for v, _ in g])
        ns = sorted({n for _, n in g})
        if len(ns) >= 2:
            err = float(np.std(vals, ddof=1)) if vals.size > 2 else float(np.ptp(vals) / 2)
            # statistical error: photon half-sampling of the runs whose measured width is this scale
            pe = [p["perr"] for p in points if np.isfinite(p.get("perr", np.nan))
                  and np.isfinite(p.get("sigma", np.nan)) and vals.min() / (1 + tol) <= p["sigma"] <= vals.max() * (1 + tol)]
            stable.append(dict(value=float(np.median(vals)), err=err, ns=ns,
                               stat=float(np.median(pe)) if pe else np.nan))
    out["scan_n_resolved"] = len(stable)
    out["scan_scales"] = "; ".join(f"{s['value']:.4g} +-{s['stat']:.2g}(stat) +-{s['err']:.2g}(N) "
                                   f"(N={','.join(map(str, s['ns']))})" for s in stable)
    if not stable:
        out.update(scan_status="unstable")
        return out
    out.update(scan_status="plateau", scan_sigma=stable[0]["value"], scan_sigma_err=stable[0]["err"],
               scan_sigma_stat=stable[0]["stat"])
    return out


def run_scan(opts, run):
    """Run `run(opts)` for each N of opts['nbin_scan'] and collect sigma_CCF(N)."""
    ns = sorted({int(x) for x in str(opts["nbin_scan"]).replace(" ", "").split(",") if x})
    if not ns or min(ns) < 1:
        raise SystemExit("--nbin-scan needs a list of positive integers, e.g. 5,10,20,40")
    outdir = opts["outdir"]
    os.makedirs(outdir, exist_ok=True)
    seed = opts.get("seed")
    if seed is None:                      # the same realizations seed for every N
        seed = int(np.random.SeedSequence().generate_state(1)[0])
    reports = {}
    for n in ns:
        sub = dict(opts, nbin=n, outdir=os.path.join(outdir, f"nbin_{n}"), seed=seed)
        sub.pop("nbin_scan", None)
        print(f"\n[nbin-scan] N = {n} ph/bin -> {sub['outdir']}", flush=True)
        run(sub)
        path = os.path.join(sub["outdir"], "report.json")
        if os.path.isfile(path):
            reports[n] = json.load(open(path))
    if not reports:
        raise SystemExit("[nbin-scan] no report produced")

    split = (opts.get("procedure") or "auto") != "DP"
    rows, per_pair = [], {}
    for n, rep in reports.items():
        rate = {s["band"]: s.get("gross_rate") for s in rep.get("series", [])}
        for r in rep.get("lags", []):
            key = (r.get("window"), r.get("band_a"), r.get("band_b"))
            ra = rate.get(r.get("band_a")) or np.nan
            dt = (2 if split else 1) * n / ra if ra and ra > 0 else np.nan
            sm = float(r.get("sigma_mean_ccf") or np.nan)
            row = dict(window=key[0], band_a=key[1], band_b=key[2], nbin=n, dt_bin=dt,
                       sigma_mean_ccf=sm, err_lo=r.get("sigma_mean_ccf_err_lo"),
                       err_hi=r.get("sigma_mean_ccf_err_hi"), all_widths=r.get("sigma_mean_scales"),
                       sigma_over_dt=sm / dt if dt else np.nan,
                       split_sigma_peak=r.get("var_peak"), split_err_lo=r.get("var_err_lo"),
                       split_err_hi=r.get("var_err_hi"), split_estimator=r.get("var_estimator"),
                       lag=r.get("lag"), lag_err=r.get("lag_err"))
            rows.append(row)
            per_pair.setdefault(key, []).append(dict(N=n, dt=dt, sigma=sm, err=_err(r),
                                                     lo=r.get("sigma_mean_ccf_err_lo"),
                                                     hi=r.get("sigma_mean_ccf_err_hi"),
                                                     widths=r.get("sigma_mean_scales") or "",
                                                     split=r.get("var_peak"),
                                                     perr=float(r.get("sigma_pboot_err") or np.nan)))
    with open(os.path.join(outdir, "nbin_scan.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    verdicts = {k: classify(v) for k, v in per_pair.items()}
    L = [f"# sigma_CCF vs photons per bin (--nbin-scan {','.join(map(str, ns))}, seed {seed})",
         "# dt = mean bin duration (" + ("2N/r, MDP halves" if split else "N/r") + "); resolved: sigma >= 2 dt"]
    for k, pts in per_pair.items():
        L.append(f"\n[window {k[0]}  {k[1]} vs {k[2]}]")
        L.append(f"  {'N':>5} {'dt [ms]':>9} {'sigma mean CCF [ms]':>24} {'sigma/dt':>9}  "
                 f"{'all widths [ms]':<28} {'split peak [ms]':>15}")
        for p in sorted(pts, key=lambda p: p["N"]):
            wd = ", ".join(f"{1e3 * float(x):.3g}" for x in str(p["widths"]).split(";") if x)
            L.append(f"  {p['N']:>5} {1e3 * p['dt']:>9.3g} {1e3 * p['sigma']:>12.4g} -{1e3 * float(p['lo'] or np.nan):<5.2g}"
                     f" +{1e3 * float(p['hi'] or np.nan):<5.2g} {p['sigma'] / p['dt']:>9.2g}  {wd:<28} "
                     f"{1e3 * float(p['split'] or np.nan):>15.4g}")
        v = verdicts[k]
        txt = {"plateau": "STABLE scale(s) (same width within 15% for >= 2 N); sigma_CCF = the narrowest",
               "unstable": "UNSTABLE: widths follow the binning, none confirmed by two N",
               "upper_limit": "UPPER LIMIT: no N gives a width >= 2 bins (binning-dominated)"}[v["scan_status"]]
        L.append(f"  -> {txt}")
        if v["scan_scales"]:
            L.append(f"     stable scales [s]: {v['scan_scales']}")
        L.append(f"     sigma_CCF = {1e3 * v['scan_sigma']:.4g} +- {1e3 * v['scan_sigma_stat']:.2g} (stat, photon "
                 f"half-sampling) +- {1e3 * v['scan_sigma_err']:.2g} (spread over N) ms")
    txt = "\n".join(L)
    print("\n" + txt)
    with open(os.path.join(outdir, "nbin_scan.txt"), "w") as f:
        f.write(txt + "\n")
    try:
        _plot(per_pair, verdicts, os.path.join(outdir, "nbin_scan.png"), opts.get("object_name") or "")
    except Exception as exc:                                   # noqa: BLE001
        print(f"[nbin-scan] plot failed: {exc}")

    # report.json of the scan (for run_batch): the run with the smallest N, plus the verdict
    base = dict(reports[min(reports)])
    lags = []
    for r in base.get("lags", []):
        r = dict(r)
        r.update(verdicts.get((r.get("window"), r.get("band_a"), r.get("band_b")), {}))
        r["scan_nbins"] = ",".join(map(str, ns))
        lags.append(r)
    base.update(lags=lags, nbin_scan=dict(nbins=ns, seed=seed, rows=rows))
    with open(os.path.join(outdir, "report.json"), "w") as f:
        json.dump(base, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"[delays] done in scan -> {outdir}")
    return verdicts


def _plot(per_pair, verdicts, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5))
    allx = []
    for k, pts in per_pair.items():
        pts = sorted(pts, key=lambda p: p["N"])
        x = np.array([p["dt"] for p in pts]) * 1e3
        y = np.array([p["sigma"] for p in pts]) * 1e3
        lo = np.array([float(p["lo"] or np.nan) for p in pts]) * 1e3
        hi = np.array([float(p["hi"] or np.nan) for p in pts]) * 1e3
        v = verdicts[k]
        first = True
        for xi, p in zip(x, pts):
            ww = [1e3 * float(t) for t in str(p.get("widths") or "").split(";") if t]
            ax.plot([xi] * len(ww), ww, "o", color="tab:blue", ms=5,
                    label=f"{k[1]} vs {k[2]}: widths of the mean CCF" if first else None)
            first = False
            for wv in ww:
                ax.annotate(f"N={p['N']}", (xi, wv), textcoords="offset points", xytext=(5, -10), fontsize=6)
        if np.isfinite(v["scan_sigma"]):
            ax.axhspan(1e3 * (v["scan_sigma"] - v["scan_sigma_err"]), 1e3 * (v["scan_sigma"] + v["scan_sigma_err"]),
                       color="tab:green", alpha=0.2, label=f"sigma_CCF ({v['scan_status']})")
        allx += list(x)
    xx = np.linspace(0, 1.05 * np.nanmax(allx), 50)
    ax.plot(xx, 2 * xx, "k--", lw=1, label=r"$\sigma_{CCF} = 2\,\Delta t_{bin}$ (resolved above)")
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    ax.set_xlabel(r"mean bin duration $\Delta t_{bin}$ [ms]")
    ax.set_ylabel(r"width of the mean CCF $\sigma_{CCF}$ [ms]")
    ax.set_title(f"{title}  sigma_CCF vs binning", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
