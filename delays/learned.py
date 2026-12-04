"""
--fit learned: analysis parameters learned from hand-tuned auto-correlation analyses.

Gradient-boosting models (ml_train/train.py) trained on the GRB library analysed
by hand predict, from features of the burst (delays.learned_features):
  1. N photons per bin and CCF resolution (features at N = 10, res = T90/2000);
  2. the fit width of the auto-correlation peak (features at the predicted N, res).
The Gaussian is always centred on 0. Valid only for auto-correlations / same-band
splits, the case the models were trained on.

Two models (--learned-model): "short", trained on the 100 short GRBs analysed by hand with
run_batch.py --fit manual --nbin manual (ml_train/build_short_dataset.py), and "long", trained on
the hand-made library restricted to T90 >= 2 s; "auto" (default) picks short if the catalogue
T90 < 2 s. "all" is the previous model trained on the whole library.

Values given on the command line (--nbin, --res) take precedence over the predicted ones.
"""
import os
import pickle
import warnings

import numpy as np

from .learned_features import burst_features

_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL_PATHS = dict(short=os.path.join(_DIR, "learned_fit_short.pkl"),
                   long=os.path.join(_DIR, "learned_fit_long.pkl"),
                   all=os.path.join(_DIR, "learned_fit.pkl"))
MODEL_PATH = MODEL_PATHS["all"]
SHORT_T90 = 2.0
_MODELS = {}


def model_kind(kind, t90):
    """auto -> short if T90 < 2 s, else long."""
    if kind in (None, "auto"):
        return "short" if (t90 is not None and t90 < SHORT_T90) else "long"
    return kind


def load_model(kind="all", path=None):
    p = path or MODEL_PATHS[kind]
    if p not in _MODELS:
        if not os.path.exists(p):
            raise RuntimeError(f"learned model not found ({p}): run ml_train/train.py")
        with open(p, "rb") as f:
            _MODELS[p] = pickle.load(f)
        try:
            import sklearn
            if sklearn.__version__ != _MODELS[p].get("sklearn_version"):
                warnings.warn(f"learned model saved with sklearn {_MODELS[p].get('sklearn_version')}, "
                              f"running {sklearn.__version__}: retrain if predictions look wrong")
        except ImportError as exc:
            raise RuntimeError("--fit learned requires scikit-learn") from exc
    return _MODELS[p]


def _predict(target, feats, kind="all"):
    m = load_model(kind)[target]
    x = np.array([feats.get(c, np.nan) for c in m["cols"]], float)
    x = np.where(np.isfinite(x), x, m["med"])
    return float(10 ** m["model"].predict(x[None, :])[0])


def _nice_nbin(n):
    steps = np.array([5, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 100, 125, 150, 200, 250,
                      300, 400, 500, 750, 1000, 1500, 2000, 3000, 5000])
    return int(steps[np.argmin(np.abs(np.log(steps / n)))])


def predict_nbin_res(t, start, stop, core_start, core_stop, seed=0, kind="all"):
    """N photons/bin and CCF resolution (rounded to a power of ten, as chosen by hand)."""
    t90 = core_stop - core_start
    f = burst_features(t, start, stop, core_start, core_stop, nbin=10, res=t90 / 2000, seed=seed)
    nbin = _nice_nbin(_predict("nbin", f, kind))
    res = 10.0 ** np.round(np.log10(_predict("res", f, kind)))
    return nbin, float(res)


def predict_fit_width(t, start, stop, core_start, core_stop, nbin, res, seed=0, kind="all"):
    f = burst_features(t, start, stop, core_start, core_stop, nbin=nbin, res=res, seed=seed)
    return min(_predict("fw", f, kind), core_stop - core_start)
