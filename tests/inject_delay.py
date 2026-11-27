#!/usr/bin/env python3
"""
Inject a known delay into the events of one energy band of an event file.

Copies the FITS file, adds `--delay` seconds to the time of every event in the
given band (energies computed as the pipeline does, so it works for any
supported instrument), re-sorts the events in time and writes the new file.
The other extensions (GTI, EBOUNDS, headers) are left unchanged.

Example:
    python tests/inject_delay.py in.fits out.fits --band 50-100keV --delay 1.0
"""

import argparse
import os
import sys

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from delays.io import (TIME_COLUMNS, _col, _energy_keV, _find_events_hdu,  # noqa: E402
                       _hdr_get, parse_band)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("infile")
    p.add_argument("outfile")
    p.add_argument("--band", required=True, help="band to delay, e.g. 50-100keV")
    p.add_argument("--delay", type=float, required=True, help="delay in seconds (>0: band lags)")
    p.add_argument("--pi-gain", type=float)
    p.add_argument("--pi-offset", type=float)
    p.add_argument("--energy-column")
    a = p.parse_args()

    band = parse_band(a.band)
    with fits.open(a.infile) as hdul:
        ev = _find_events_hdu(hdul)
        tel = str(_hdr_get(hdul, "TELESCOP", "") or "")
        ins = str(_hdr_get(hdul, "INSTRUME", "") or "")
        e_lo, e_hi = _energy_keV(hdul, ev, tel, ins, a.energy_column, a.pi_gain, a.pi_offset)
        tcol = next(_col(ev, c) for c in TIME_COLUMNS if _col(ev, c))
        m = (e_lo >= band.emin) & (e_hi <= band.emax)
        data = ev.data.copy()
        # the delay is in seconds; TIME may be in days (e.g. INTEGRAL/IBAS, TIMEUNIT = 'd')
        unit = str(ev.header.get("TIMEUNIT", ev.columns[tcol].unit or "s")).strip().lower()
        scale = 86400.0 if unit in ("d", "day", "days") else 1.0
        data[tcol] = data[tcol] + np.where(m, a.delay / scale, 0.0)
        order = np.argsort(data[tcol], kind="stable")
        new = fits.BinTableHDU(data=data[order], header=ev.header, name=ev.name)
        out = fits.HDUList([h if h is not ev else new for h in hdul])
        out[0].header["HISTORY"] = f"inject_delay: {a.delay} s added to {band.label} ({int(m.sum())} events)"
        out.writeto(a.outfile, overwrite=True)
    print(f"{int(m.sum())} events in {band.label} delayed by {a.delay} s -> {a.outfile}")


if __name__ == "__main__":
    main()
