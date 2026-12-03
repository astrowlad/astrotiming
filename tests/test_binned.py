"""Binned light curves (SPI-ACS-like) as pseudo-photons, text orbits, event-vs-binned lag."""
import csv
import os
import sys

import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from delays.io import is_binned_fits, load_events, read_binned_lightcurve  # noqa: E402

MJDREF = 51910.0 + 64.184 / 86400.0
T0 = 600000000.0


def burst_rate(t):
    """Spiky burst: narrow pulses (30-80 ms) over ~5 s, peak ~ 20 kcts/s."""
    rng = np.random.default_rng(7)
    centres = np.sort(rng.uniform(0.3, 4.7, 25))
    widths = rng.uniform(0.03, 0.08, 25)
    amps = rng.uniform(5e3, 2e4, 25)
    return sum(a * np.exp(-0.5 * ((t - c) / w) ** 2) for a, c, w in zip(amps, centres, widths))


def poisson_times(rate_fn, t_lo, t_hi, bkg, rng, dt=1e-4):
    grid = np.arange(t_lo, t_hi, dt)
    lam = (rate_fn(grid) + bkg) * dt
    n = rng.poisson(lam)
    return np.repeat(grid, n) + rng.uniform(0, dt, n.sum())


def write_events(path, t_rel):
    ev = fits.BinTableHDU.from_columns([
        fits.Column("TIME", "D", array=T0 + t_rel, unit="s"),
        fits.Column("ENERGY", "E", array=np.full(t_rel.size, 100.0), unit="keV")], name="EVENTS")
    gti = fits.BinTableHDU.from_columns([fits.Column("START", "D", array=[T0 - 20]),
                                         fits.Column("STOP", "D", array=[T0 + 25])], name="GTI")
    hdus = fits.HDUList([fits.PrimaryHDU(), ev, gti])
    for h in hdus:
        h.header.update(TELESCOP="TESTA", MJDREFI=51910, MJDREFF=MJDREF - 51910, TIMESYS="TT", TRIGTIME=T0)
    hdus.writeto(path, overwrite=True)


def write_binned(path, t_rel, width=0.05, rate=False):
    edges = np.arange(-20, 25 + width / 2, width)
    c, _ = np.histogram(t_rel, edges)
    cols = [fits.Column("TIME", "D", array=T0 + edges[:-1], unit="s")]
    cols.append(fits.Column("RATE", "E", array=c / width) if rate else fits.Column("COUNTS", "J", array=c))
    lc = fits.BinTableHDU.from_columns(cols, name="RATE")
    lc.header.update(TIMEDEL=width, TIMEPIXR=0.0)
    hdus = fits.HDUList([fits.PrimaryHDU(), lc])
    for h in hdus:
        h.header.update(TELESCOP="TESTB", MJDREFI=51910, MJDREFF=MJDREF - 51910, TIMESYS="TT")
    hdus.writeto(path, overwrite=True)
    return c


def test_binned_reader_counts_and_centroids(tmp_path):
    rng = np.random.default_rng(1)
    t = poisson_times(burst_rate, -20, 25, 2000.0, rng)
    p = str(tmp_path / "lc.fits")
    c = write_binned(p, t)
    assert is_binned_fits(p)
    r = read_binned_lightcurve(p)
    assert r["time"].size == c.sum() and not r["has_energy"] and r["timedel"] == 0.0
    edges = T0 + np.arange(-20, 25 + 0.025, 0.05)
    c2, _ = np.histogram(r["time"], edges)
    assert np.array_equal(c, c2)                       # every pseudo-photon stays in its bin
    p2 = str(tmp_path / "lc_rate.fits")
    write_binned(p2, t, rate=True)
    assert read_binned_lightcurve(p2)["time"].size == c.sum()   # RATE * width -> counts
    # ASCII with header keywords and TIMEPIXR = 0.5 (bin centres)
    p3 = str(tmp_path / "lc.txt")
    with open(p3, "w") as f:
        f.write(f"# MJDREF = {MJDREF}\n# TIMESYS = TT\n# TIMEPIXR = 0.5\n# TIMEDEL = 0.05\n")
        for e, n in zip(np.arange(-20, 25, 0.05)[:c.size], c):
            f.write(f"{T0 + e + 0.025:.6f} {n}\n")
    r3 = read_binned_lightcurve(p3)
    c3, _ = np.histogram(r3["time"], edges)
    assert np.array_equal(c, c3)
    ev, _ = load_events([p3], t0=T0, binned=True)
    assert ev.time.size == c.sum()


def test_event_vs_binned_lag(tmp_path):
    """Burst seen by an event instrument (A) and, 8 ms later, by a 50 ms binned one (B)."""
    rng = np.random.default_rng(3)
    delay = 0.008
    ta = poisson_times(burst_rate, -20, 25, 1500.0, rng)
    tb = poisson_times(lambda t: 3 * burst_rate(t - delay), -20, 25, 60000.0, rng)
    pa, pb = str(tmp_path / "a.fits"), str(tmp_path / "b_lc.fits")
    write_events(pa, ta)
    write_binned(pb, tb)
    out = str(tmp_path / "run")
    sys.path.insert(0, os.path.dirname(HERE))
    import run_delays
    run_delays.main(["--files-a", pa, "--files-b", pb, "--tstart", "0", "--tstop", "5",
                     "--band-a", "10-1000keV", "--band-b", "10-1000keV", "--mode", "simple",
                     "--max-lag", "0.1", "--nsim", "60", "--seed", "1", "--plots", "summary",
                     "--outdir", out])
    r = next(csv.DictReader(open(os.path.join(out, "lags.csv"))))
    lag, err = float(r["lag"]), float(r["lag_err"])
    # convention: lag > 0 means A lags B; here B arrives later -> lag = -delay
    assert err < 0.006, err
    assert abs(lag + delay) < max(3 * err, 0.003), (lag, err)
