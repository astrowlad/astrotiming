"""Compare the new adaptive light curve with `rate_evaluation` from the original script."""
import ast, os, sys, math
import numpy as np
from math import log
from statistics import NormalDist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from delays.lightcurve import adaptive_lightcurve
from delays.ccf import ccf
from delays.simulate import simulate_toas

ORIG = os.path.join(HERE, "original_rate_evaluation.py")   # verbatim copy of the original function


def load_original():
    src = open(ORIG).read()
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "rate_evaluation")
    ns = dict(np=np, NormalDist=NormalDist, log=log)
    exec(compile(ast.Module([fn], []), "orig", "exec"), ns)
    return ns["rate_evaluation"]


def test_lightcurve_equivalence():
    orig = load_original()
    rng = np.random.default_rng(1)
    for trial in range(300):
        n_ph = int(rng.integers(1, 400))
        toa = np.sort(np.concatenate([rng.uniform(-10, 20, n_ph // 3),
                                      rng.normal(3, 1.5, n_ph - n_ph // 3)]))
        N = int(rng.integers(1, 15))
        args = (toa, N, -10.0, 20.0, 0.0, 7.0)
        try:
            r0, t0 = orig(*args)
        except ValueError:
            continue
        t1, r1 = adaptive_lightcurve(toa, N, -10.0, 20.0, 0.0, 7.0, edge_fix=True)
        assert t0.shape == t1.shape, (trial, t0.shape, t1.shape)
        assert np.allclose(t0, t1) and np.allclose(r0, r1), trial


def test_ccf_sign():
    res = 0.01
    t = np.arange(0, 30, res)
    b = np.exp(-0.5 * ((t - 10) / 0.8) ** 2)
    a = np.exp(-0.5 * ((t - 10.5) / 0.8) ** 2)   # A lags by 0.5 s
    for m in ("classic", "pearson"):
        lg, c = ccf(a, b, res, m)
        assert abs(lg[np.argmax(c)] - 0.5) < 2 * res, m


def test_simulation_rate():
    rng = np.random.default_rng(0)
    times = np.array([0, 1, 2, 5.0])
    rates = np.array([10, 200, 50, 50.0])
    expected = np.trapz(rates, times)
    n = [simulate_toas(times, rates, rng).size for _ in range(400)]
    assert abs(np.mean(n) - expected) < 4 * math.sqrt(expected / 400)
    t = np.concatenate([simulate_toas(times, rates, rng) for _ in range(200)])
    frac_first = np.mean(t < 1) ; assert abs(frac_first - 105 / expected) < 0.01


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("OK", name)
