"""Trigger (delays/trigger.py): Poisson intervals, false-alarm rate, injected burst."""
import os
import sys

import numpy as np
from scipy.special import erf, gammainc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from delays import trigger as tr  # noqa: E402


def test_intervals():
    """Equal density and the right CL (Eqs. 20-21), any N and sigma."""
    for k in (1, 2, 3, 4, 5, 2.5):
        cl = erf(k / np.sqrt(2))
        for n in (1, 3, 10, 100, 1000, 30000):
            em, ep = tr.eps_interval(n, k)
            lo, hi = n * em, n * ep
            assert abs((n * np.log(lo) - lo) - (n * np.log(hi) - hi)) < 1e-8
            got = gammainc(n + 1, hi) - gammainc(n + 1, lo)
            assert abs(got - cl) < 1e-9 * max(1, 1 / (1 - cl)) * (1 - cl), (k, n, got, cl)
    # Table 1 of the paper (1 sigma)
    assert abs(tr.eps_interval(10, 1)[0] - 0.714) < 2e-3
    assert abs(tr.eps_interval(100, 1)[1] - 1.103) < 2e-3
    print("intervals: ok")


def test_false_alarm():
    """On pure Poisson background the excess fraction matches p_FA."""
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(-100, 500, rng.poisson(1000 * 600)))
    gti = np.array([[t[0], t[-1]]])
    bkg = tr.fit_background(t, gti, 1.0)
    for n in (10, 50):
        lc = tr.flag_points(tr.adaptive_lc(t, n), bkg, 3, "contiguous")
        p, m = lc["p_fa"], lc["tc"].size
        obs = lc["excess"].mean()
        assert abs(obs - p) < 4 * np.sqrt(p / m), (n, obs, p)
    print("false alarm: ok")


def test_injected_burst():
    """FRED pulse 5-45 s over a sloped background: window found, nothing else."""
    rng = np.random.default_rng(3)
    lo, hi, dt = -60.0, 200.0, 1e-3
    grid = np.arange(lo, hi, dt)
    x = np.clip(grid - 5, 0, None)
    src = 3000 * (1 - np.exp(-x / 2)) * np.exp(-x / 10)
    lam = (800 + 0.5 * grid + src) * dt
    n = rng.poisson(lam)
    t = np.sort(np.repeat(grid, n) + rng.uniform(0, dt, n.sum()))
    gti = np.array([[t[0], t[-1]]])
    res = tr.find_burst(t, gti, sigma=3, verbose=False,
                        N_grid=[5, 10, 20, 50, 100, 200, 500])
    nopt, windows, bkg = res["N"], res["windows"], res["bkg"]
    assert len(windows) == 1, windows
    w = windows[0]
    # the tail is detected while src/bkg > 1/eps- - 1 (~ 0.2-0.3 here): t ~ 25-35 s
    assert 4 < w["tstart"] < 7 and 22 < w["tstop"] < 45, w
    print(f"injected burst: ok, N={nopt}, window [{w['tstart']:.2f}, {w['tstop']:.2f}] s")
    # T90 of the injected pulse (true values from the model)
    cum = np.cumsum(src) * dt
    t05, t95 = grid[np.searchsorted(cum, 0.05 * cum[-1])], grid[np.searchsorted(cum, 0.95 * cum[-1])]
    r = tr.t90_from_trigger(t, bkg, windows)
    assert abs(r["t_start"] - t05) < 4 * r["err_start"] + 0.5, (r, t05)
    # the faint exponential tail beyond the integration interval (window +- 0.5 x duration)
    # is lost: T95 comes out early by ~4 s for this 10 s decay (known bias)
    assert t95 - 8 < r["t_stop"] < t95 + 4 * r["err_stop"] + 0.5, (r, t95)
    print(f"T90: ok, {r['t90']:.2f} +- {r['err_t90']:.2f} s "
          f"[{r['t_start']:.2f}, {r['t_stop']:.2f}] (true {t95 - t05:.2f} s [{t05:.2f}, {t95:.2f}])")


if __name__ == "__main__":
    test_intervals()
    test_false_alarm()
    test_injected_burst()
