#!/usr/bin/env python3
"""
Build the example data set shipped with the package: 4 GRBs (Fermi/GBM long and
short, Insight-HXMT/HE, INTEGRAL/IBAS) taken from the hand-analysed GRB libraries.
The HXMT burst is among those whose photon counts in the hand-made analysis
are reproduced within 3% by the package (nominal HE energy calibration).

The original event files are trimmed in time around the burst (the analysis
window used by hand, extended on each side) so that the repository stays small:
event tables are cut row by row, GTI tables are clipped to the kept interval,
every other HDU and all header keywords are kept unchanged (a HISTORY card
records the cut). For each burst a JSON configuration with the parameters of the
hand-made analysis (t0, T90, band, padding) is written in configs/.

The short burst (GRB 090510A) is kept over +-60 s around the burst, enough for the
background fit of run_trigger.py.

Usage:  python make_examples.py /path/to/New_GRB_library/test_GRB /path/to/short_fermi_grb
"""
import json
import os
import sys

import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))

# folder, files, t0 (s, file time system), T90 [s from t0], band, padding factor,
# instrument, extra options; reference = hand-made analysis (N ph/bin, res, fit
# width, MC sigma_CCF median, MC lag std), from the GRB library
BURSTS = [
    dict(name="GRB140508A_GBM", folder="bn140508128", files=["glg_tte_n10_bn140508128_v00.fit"],
         t0=421211037.598066, t90=(2.0, 49.0), band="10-1000keV", pad=1.5, inst="Fermi/GBM",
         note="long, single NaI",
         ref=dict(nbin=100, res=1e-3, fit_width=0.25, sigma_ccf=0.213007, lag_std=0.010029)),
    dict(name="GRB210112A_HXMT", folder="bn210112068_nHXMT", files=["HEB210112068_HE-Evt.fits"],
         t0=285039339.55, t90=(147.0, 165.0), band="10-1000keV", pad=1.5, inst="Insight-HXMT/HE",
         note="long, bright", min_dt=1e-6,
         ref=dict(nbin=750, res=1e-3, fit_width=0.1, sigma_ccf=0.133086, lag_std=0.035483)),
    dict(name="GRB110112A_INTEGRAL", folder="bn110112", files=["IBAS110112.fits"],
         t0=348186361.474, t90=(-3.8, 2.8), band="0-1000keV", pad=1.5, inst="INTEGRAL/IBAS",
         note="faint, single CCF peak; t0 = GBM trigger 22:24:55.290 UTC as TT in IJD*86400 s",
         ref=dict(nbin=10, res=1e-3, fit_width=0.1, sigma_ccf=0.031863, lag_std=0.027385)),
    dict(name="GRB090510A_GBM", folder="bn090510016", files=["glg_tte_n6_bn090510016_v00.fits"],
         lib="short", t0=263607781.97109, t90=(-0.048, 0.912), band="10-900keV", pad=1.5,
         inst="Fermi/GBM", note="short, single NaI", margin=60.0,
         ref=dict(nbin=10, res=1e-3, fit_width=0.05, sigma_ccf=0.019331, lag_std=0.002665)),
]


def _time_factor(hdu):
    """Seconds per unit of the TIME column of this HDU."""
    u = str(hdu.header.get("TIMEUNIT", "s")).strip().lower()
    return 86400.0 if u in ("d", "day", "days") else 1.0


def trim(src, dst, lo, hi, f_days=None):
    """Keep events in [lo, hi] (s); clip GTIs; keep all other HDUs and keywords."""
    with fits.open(src) as hdul:
        f = f_days or 1.0
        for h in hdul:
            if isinstance(h, fits.BinTableHDU) and "TIMEUNIT" in h.header:
                f = _time_factor(h)
                break
        out = fits.HDUList()
        for h in hdul:
            if not isinstance(h, fits.BinTableHDU):
                out.append(h.copy())
                continue
            names = [n.upper() for n in h.columns.names]
            d = h.data
            if "TIME" in names and d is not None and len(d):
                t = d[h.columns.names[names.index("TIME")]] * f
                d = d[(t >= lo) & (t <= hi)]
            elif "START" in names and "STOP" in names and d is not None and len(d):
                s = d[h.columns.names[names.index("START")]] * f
                e = d[h.columns.names[names.index("STOP")]] * f
                d = d[(e > lo) & (s < hi)].copy()
                cs, ce = h.columns.names[names.index("START")], h.columns.names[names.index("STOP")]
                d[cs] = np.maximum(d[cs], lo / f)
                d[ce] = np.minimum(d[ce], hi / f)
            nh = fits.BinTableHDU(data=d, header=h.header.copy(), name=h.name)
            out.append(nh)
        out[0].header.add_history(f"delays_v3 example: events trimmed to [{lo:.6f}, {hi:.6f}] s "
                                  f"(file time system) from {os.path.basename(src)}")
        out.writeto(dst, overwrite=True)


def main(lib, short_lib=None):
    data_dir = os.path.join(HERE, "data")
    cfg_dir = os.path.join(HERE, "configs")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(cfg_dir, exist_ok=True)
    table = []
    for b in BURSTS:
        t90 = b["t90"][1] - b["t90"][0]
        pad = b["pad"] * t90
        margin = b.get("margin", max(t90, 2.0))
        lo = b["t0"] + b["t90"][0] - pad - margin
        hi = b["t0"] + b["t90"][1] + pad + margin
        dst_dir = os.path.join(data_dir, b["name"])
        os.makedirs(dst_dir, exist_ok=True)
        files = []
        for fn in b["files"]:
            src = os.path.join(short_lib if b.get("lib") == "short" else lib, b["folder"], fn)
            stem, ext = os.path.splitext(fn)
            dst = os.path.join(dst_dir, f"{stem}_trim{ext}")
            trim(src, dst, lo, hi)
            files.append(os.path.relpath(dst, HERE))
            print(f"{b['name']}: {fn} -> {os.path.getsize(dst) / 1e6:.1f} MB")
        # paths relative to the config file (run_delays.py resolves them from there)
        cfg = {"files-a": [os.path.join("..", f) for f in files],
               "t0": b["t0"], "tstart": b["t90"][0], "tstop": b["t90"][1],
               "pad-factor": b["pad"], "mode": "autocorr", "band-a": b["band"]}
        if b.get("min_dt"):
            cfg["min-dt"] = b["min_dt"]
        with open(os.path.join(cfg_dir, b["name"] + ".json"), "w") as f:
            json.dump(cfg, f, indent=2)
        table.append(dict(name=b["name"], instrument=b["inst"], note=b["note"], t90=t90, **b["ref"]))
    with open(os.path.join(HERE, "reference.json"), "w") as f:
        json.dump(table, f, indent=2)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(*sys.argv[1:])
