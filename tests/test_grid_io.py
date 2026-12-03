"""GRID-like files: several EVENTSn extensions, single-channel noise filter, UTC t0."""
import os
import sys

import numpy as np
from astropy.io import fits
from astropy.time import Time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from delays.io import (Band, is_iso_time, load_events, read_event_file,  # noqa: E402
                       single_channel_noise_masks, utc_to_met)

MJDREF = 58119.0 + 69.184 / 86400.0      # 2018-01-01 00:00 UTC expressed in TT, as in GRID files
T0_UTC = "2023-07-03T22:53:07.384"


def make_grid_file(path, seed=0, noisy_channel=1):
    """4 channels, 200 s of background (100 cts/s each), a 2 s burst common to all channels
    at t0, and 150 ms noise bursts every 4.5 s in one channel only."""
    rng = np.random.default_rng(seed)
    met0 = utc_to_met(T0_UTC, MJDREF, "TT")
    ebounds = fits.BinTableHDU.from_columns([
        fits.Column("Channel", "I", array=np.arange(115)),
        fits.Column("E_MIN", "D", array=10.0 * 1.04 ** np.arange(115), unit="keV"),
        fits.Column("E_MAX", "D", array=10.0 * 1.04 ** np.arange(1, 116), unit="keV"),
    ], name="EBOUNDS")
    gti = fits.BinTableHDU.from_columns([
        fits.Column("START", "D", array=[met0 - 100]), fits.Column("STOP", "D", array=[met0 + 100])],
        name="GTI")
    hdus = [fits.PrimaryHDU(), ebounds, gti]
    truth = {}
    for k in range(4):
        t = [rng.uniform(met0 - 100, met0 + 100, 20000),
             met0 + rng.exponential(0.5, 1500)]                      # real burst: all channels
        burst = t[1].size
        if k == noisy_channel:
            for s in np.arange(met0 - 95, met0 + 95, 4.5):
                if abs(s - met0) > 5:                                  # keep away from the burst
                    t.append(s + rng.uniform(0, 0.15, 400))
        t = np.sort(np.concatenate(t))
        pi = rng.integers(10, 100, t.size).astype(np.int16)
        truth[k] = (t.size, burst)
        hdus.append(fits.BinTableHDU.from_columns([
            fits.Column("TIME", "D", array=t, unit="s"), fits.Column("PI", "I", array=pi),
            fits.Column("EVT_TYPE", "B", array=np.ones(t.size, np.uint8))], name=f"EVENTS{k}"))
    for h in hdus:
        h.header["INSTRUME"] = "GRID-07"
        h.header["TIMESYS"] = "TT"
        h.header["MJDREFI"] = 58119
        h.header["MJDREFF"] = MJDREF - 58119
    fits.HDUList(hdus).writeto(path, overwrite=True)
    return met0, truth


def test_iso_and_utc_to_met():
    assert is_iso_time("2023-07-03T22:53:07.384") and is_iso_time("2023-07-03 22:53:07")
    assert not is_iso_time("auto") and not is_iso_time("12345.6")
    met = utc_to_met(T0_UTC, MJDREF, "TT")
    ref = (Time(T0_UTC, scale="utc").tt - Time(MJDREF, format="mjd", scale="tt")).to_value("s")
    assert abs(met - ref) < 1e-6
    # the reference itself is 2018-01-01T00:00:00 UTC
    assert abs(utc_to_met("2018-01-01T00:00:00", MJDREF, "TT")) < 1e-6


def test_noise_masks_keep_common_burst():
    rng = np.random.default_rng(3)
    bkg = [rng.uniform(0, 100, 10000) for _ in range(3)]
    common = rng.normal(50, 0.2, 500)
    noise = 20 + rng.uniform(0, 0.15, 300)
    times = [np.sort(np.concatenate([b, common])) for b in bkg]
    times[1] = np.sort(np.concatenate([times[1], noise]))
    keeps, nflag = single_channel_noise_masks(times)
    assert nflag[0] == 0 and nflag[2] == 0 and nflag[1] > 0
    removed = times[1][~keeps[1]]
    assert removed.size >= 300 and np.all((removed > 19.8) & (removed < 20.3))
    for t, k in zip(times, keeps):        # the common burst is untouched
        assert np.all(k[(t > 49) & (t < 51)])


def test_read_grid_file(tmp_path):
    path = str(tmp_path / "G07_evt_test.fits")
    met0, truth = make_grid_file(path)
    raw = read_event_file(path, spike_filter=False)
    assert raw["time"].size == sum(n for n, _ in truth.values())     # all 4 channels merged
    assert raw["telescope"] == "GRID" and raw["timesys"] == "TT"
    assert np.all(np.isfinite(raw["e_lo"]))                         # PI -> keV via EBOUNDS
    filt = read_event_file(path)                                    # automatic for GRID
    n_noise = truth[1][0] - 20000 - truth[1][1]
    assert raw["time"].size - filt["time"].size >= 0.95 * n_noise
    assert raw["time"].size - filt["time"].size <= 1.3 * n_noise
    ev, _ = load_events([path], t0=T0_UTC)
    assert abs(ev.t0 - met0) < 1e-6
    burst = ev.select(Band(10, 1000).mask(ev))
    assert np.sum((burst.time > 0) & (burst.time < 2)) > 4 * 1500 * 0.9


if __name__ == "__main__":
    import tempfile
    from pathlib import Path
    test_iso_and_utc_to_met()
    test_noise_masks_keep_common_burst()
    with tempfile.TemporaryDirectory() as d:
        test_read_grid_file(Path(d))
    print("ok")
