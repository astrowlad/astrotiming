"""XMM-Newton EPIC-pn event files: energies from PI (not PHA) and flare-filtered GTIs."""
import os
import sys

import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from delays.io import load_events  # noqa: E402


def make_pn_file(path, seed=0):
    """Source events on CCD 4 over [0, 10000] s, then filtered with a flare GTI that removes
    [3000, 5000] s, as evselect does with a time table: the file keeps STDGTI04 = [0, 10000]
    (no flare cut) and the filter table GTI00303 (CCDID = 4) = [0, 3000] + [5000, 10000].
    PI is the calibrated channel in eV; PHA is the raw ADC channel (about PI / 6)."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 10000, 20000))
    t = t[(t < 3000) | (t >= 5000)]
    pi = rng.uniform(300, 10000, t.size).astype(np.int16)
    pha = (pi / 6.0).astype(np.int16)
    ev = fits.BinTableHDU.from_columns([
        fits.Column("TIME", "D", array=t),
        fits.Column("PHA", "I", array=pha),
        fits.Column("PI", "I", array=pi),
        fits.Column("CCDNR", "B", array=np.full(t.size, 4, np.uint8)),
    ], name="EVENTS")
    for k, v in dict(TELESCOP="XMM", INSTRUME="EPN", MJDREF=50814.0, TIMESYS="TT",
                     TIMEUNIT="s", TSTART=0.0, TSTOP=10000.0).items():
        ev.header[k] = v
    hdus = [fits.PrimaryHDU(), ev]
    for ccd in range(1, 13):
        hdus.append(fits.BinTableHDU.from_columns([
            fits.Column("START", "D", array=[0.0]), fits.Column("STOP", "D", array=[10000.0])],
            name=f"STDGTI{ccd:02d}"))
    flt = fits.BinTableHDU.from_columns([
        fits.Column("START", "D", array=[0.0, 5000.0]), fits.Column("STOP", "D", array=[3000.0, 10000.0])],
        name="GTI00303")
    flt.header["CCDID"] = 4
    hdus.append(flt)
    fits.HDUList(hdus).writeto(path, overwrite=True)
    return t, pi


def test_pn_energy_from_pi(tmp_path):
    path = str(tmp_path / "pn_evts.fits")
    _, pi = make_pn_file(path)
    ev, _ = load_events([path], t0=0.0)
    assert np.allclose(np.sort(ev.e_lo), np.sort(pi * 1e-3)), "energies must come from PI (eV), not PHA"


def test_pn_flare_gti_intersected(tmp_path):
    path = str(tmp_path / "pn_evts.fits")
    make_pn_file(path)
    ev, _ = load_events([path], t0=0.0)
    gti = np.asarray(ev.gti)
    assert np.allclose(gti, [[0.0, 3000.0], [5000.0, 10000.0]]), gti
