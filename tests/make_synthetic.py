"""Synthetic FITS event files with known lags for testing the pipeline."""
import os, sys
import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from delays.simulate import simulate_toas


def grb_gbm_like(path, lag_soft=0.3, seed=1):
    """GBM-like: PHA + EBOUNDS, TRIGTIME. Soft band (<50 keV) lags by lag_soft."""
    rng = np.random.default_rng(seed)
    trig = 5.0e8
    t = np.linspace(-40, 60, 20001)
    def pulses(shift):
        return (3000 * np.exp(-0.5 * ((t - 1 - shift) / 0.3) ** 2)
                + 2000 * np.exp(-0.5 * ((t - 3 - shift) / 0.5) ** 2)
                + 1500 * np.exp(-0.5 * ((t - 5.5 - shift) / 0.4) ** 2))
    bkg = 800.0
    hard = simulate_toas(t, pulses(0.0) + bkg, rng)
    soft = simulate_toas(t, pulses(lag_soft) + bkg, rng)
    ebounds_lo = np.geomspace(8, 900, 129)[:-1]; ebounds_hi = np.geomspace(8, 900, 129)[1:]
    ch_soft = rng.integers(0, np.searchsorted(ebounds_hi, 50), soft.size)
    ch_hard = rng.integers(np.searchsorted(ebounds_lo, 100), 128, hard.size)
    time = np.concatenate([soft, hard]) + trig
    pha = np.concatenate([ch_soft, ch_hard]).astype(np.int16)
    o = np.argsort(time)
    pri = fits.PrimaryHDU(); pri.header.update(TELESCOP="GLAST", INSTRUME="GBM", TRIGTIME=trig,
                                               MJDREFI=51910, MJDREFF=7.428703703703703e-4)
    eb = fits.BinTableHDU.from_columns([fits.Column("CHANNEL", "I", array=np.arange(128)),
                                        fits.Column("E_MIN", "E", array=ebounds_lo, unit="keV"),
                                        fits.Column("E_MAX", "E", array=ebounds_hi, unit="keV")], name="EBOUNDS")
    ev = fits.BinTableHDU.from_columns([fits.Column("TIME", "D", array=time[o], unit="s"),
                                        fits.Column("PHA", "I", array=pha[o])], name="EVENTS")
    gti = fits.BinTableHDU.from_columns([fits.Column("START", "D", array=[trig - 40]),
                                         fits.Column("STOP", "D", array=[trig + 60])], name="GTI")
    for h in (eb, ev, gti):
        h.header.update(TELESCOP="GLAST", INSTRUME="GBM")
    fits.HDUList([pri, eb, ev, gti]).writeto(path, overwrite=True)


def persistent_xmm_like(path, seed=2, lag_per_dex=30.0, drift=None):
    """
    XMM-like: PI in eV, GTIs with gaps. Red-noise variability; the lag of each
    photon relative to 1 keV is lag_per_dex * log10(E/1keV) (high energies
    lag). With drift=(t_ref, slope) the lag grows with time.
    """
    rng = np.random.default_rng(seed)
    T = 60000.0
    dt = 2.0
    tg = np.arange(-500, T + 500, dt)
    # red noise ~ f^-2
    f = np.fft.rfftfreq(tg.size, dt)
    amp = np.zeros_like(f); amp[1:] = f[1:] ** -1.0
    amp[f > 0.01] = 0
    sig = np.fft.irfft(amp * np.exp(2j * np.pi * rng.random(f.size)), tg.size)
    sig = (sig - sig.mean()) / sig.std()
    base = 6.0 * np.exp(0.6 * sig)          # cts/s
    tgrid = np.linspace(-500, T + 500, tg.size)
    n_tot = rng.poisson(np.trapz(base, tg))
    # energies from a 0.3-10 keV power law
    g = 1.7
    u = rng.random(n_tot)
    E = (0.3 ** (1 - g) + u * (10 ** (1 - g) - 0.3 ** (1 - g))) ** (1 / (1 - g))
    t_emit = simulate_toas(tg, base, rng)
    t_emit = rng.permutation(np.resize(t_emit, n_tot))
    lag = lag_per_dex * np.log10(E)
    if drift is not None:
        lag = lag * (1 + drift * t_emit / T)
    t_obs = t_emit + lag
    keep = (t_obs > 0) & (t_obs < T)
    gtis = np.array([[0, 18000], [21000, 40000], [43500, 60000]], float)
    ingti = np.zeros(keep.sum(), bool)
    tt = t_obs[keep]
    for s, e in gtis:
        ingti |= (tt >= s) & (tt < e)
    tt, EE = tt[ingti], E[keep][ingti]
    o = np.argsort(tt)
    tstart = 6.5e8
    pri = fits.PrimaryHDU(); pri.header.update(TELESCOP="XMM", INSTRUME="EPN", MJDREF=50814.0)
    ev = fits.BinTableHDU.from_columns([
        fits.Column("TIME", "D", array=tt[o] + tstart, unit="s"),
        fits.Column("PI", "J", array=np.round(EE[o] * 1000).astype(int)),
        fits.Column("X", "J", array=np.full(o.size, 25000)), fits.Column("Y", "J", array=np.full(o.size, 25000)),
        fits.Column("CCDNR", "I", array=np.full(o.size, 4))], name="EVENTS")
    ev.header.update(TELESCOP="XMM", INSTRUME="EPN", TIMEDEL=0.0734)
    hd = [pri, ev]
    for ccd in range(1, 13):
        g_ = gtis + tstart if ccd == 4 else np.array([[tstart, tstart + T]])
        h = fits.BinTableHDU.from_columns([fits.Column("START", "D", array=g_[:, 0]),
                                           fits.Column("STOP", "D", array=g_[:, 1])], name=f"STDGTI{ccd:02d}")
        hd.append(h)
    fits.HDUList(hd).writeto(path, overwrite=True)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    grb_gbm_like(os.path.join(out, "synth_gbm_tte.fits"))
    persistent_xmm_like(os.path.join(out, "synth_xmm_pn.fits"))
    persistent_xmm_like(os.path.join(out, "synth_xmm_drift.fits"), seed=3, drift=2.0)
    print("ok")
