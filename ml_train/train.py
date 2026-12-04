#!/usr/bin/env python3
"""
Learn the hand-made choices of the auto-correlation analyses:
  N photons/bin, CCF resolution (from "ref_" features) and fit width (from "usr_"
  features, i.e. computed at the chosen N and resolution).

Models are compared with cross-validation grouped by GRB (a burst is never in
both the training and the test fold):
  * baseline: current ML recognition of the peak (fit width = ML width);
  * ridge: linear regression in log space (numpy, exported to JSON);
  * gbr:   gradient boosting (sklearn), for comparison only.

Usage: python train.py data/dataset.csv -o model.json
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

TARGETS = {
    "nbin": dict(prefix="ref_", y=lambda d: np.log10(d["nbin"])),
    "res": dict(prefix="ref_", y=lambda d: np.log10(d["res"])),
    "fw": dict(prefix="usr_", y=lambda d: np.log10(d["fit_amp"])),
}
DROP = {"nbin", "res", "log_nbin", "log_res", "eff_res", "t90", "n_win", "n_core", "rate_core",
        "bkg_rate", "peak_spread", "ml_k"}


def feature_cols(d, prefix):
    cols = [c for c in d.columns if c.startswith(prefix) and c[len(prefix):] not in DROP]
    cols = [c for c in cols if d[c].notna().mean() > 0.9 and d[c].std() > 0]
    if prefix == "usr_":                      # the chosen N and res are known at this stage
        cols += ["usr_log_nbin", "usr_log_res"]
    return cols


class Ridge:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.med = np.nanmedian(X, 0)
        X = np.where(np.isnan(X), self.med, X)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12
        Z = (X - self.mu) / self.sd
        self.y0 = y.mean()
        A = Z.T @ Z + self.alpha * np.eye(Z.shape[1])
        self.w = np.linalg.solve(A, Z.T @ (y - self.y0))
        return self

    def predict(self, X):
        X = np.where(np.isnan(X), self.med, X)
        return self.y0 + ((X - self.mu) / self.sd) @ self.w

    def to_json(self, cols):
        return dict(cols=cols, med=self.med.tolist(), mu=self.mu.tolist(), sd=self.sd.tolist(),
                    y0=float(self.y0), w=self.w.tolist(), alpha=self.alpha)


def group_folds(groups, k=5, seed=0):
    u = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(u)
    for i in range(k):
        test = np.isin(groups, u[i::k])
        yield ~test, test


def cv_predict(make, X, y, groups, k=5):
    pred = np.full(y.size, np.nan)
    for tr, te in group_folds(groups, k):
        pred[te] = make().fit(X[tr], y[tr]).predict(X[te])
    return pred


def report(name, y, p):
    e = p - y
    f = 10 ** np.abs(e)
    return dict(model=name, rms_dex=float(np.sqrt(np.mean(e ** 2))),
                median_factor=float(np.median(f)), within_x1_5=float(np.mean(f <= 1.5)),
                within_x2=float(np.mean(f <= 2)), within_x3=float(np.mean(f <= 3)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("-o", "--out", default="model.json")
    ap.add_argument("--alpha", type=float, default=3.0)
    ap.add_argument("--pred-out", default=None)
    ap.add_argument("--t90-min", type=float, help="only bursts with T90 >= this (s), e.g. 2 for the long model")
    ap.add_argument("--t90-max", type=float, help="only bursts with T90 < this (s)")
    ap.add_argument("--model-out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                                         "delays", "models", "learned_fit.pkl"))
    a = ap.parse_args()
    d = pd.read_csv(a.dataset)
    d = d[(d["status"] == "ok") & ~d["fw_full"].astype(bool)]
    if a.t90_min is not None:
        d = d[d["ref_t90"] >= a.t90_min]
    if a.t90_max is not None:
        d = d[d["ref_t90"] < a.t90_max]
    d = d.reset_index(drop=True)
    groups = d["grb"].to_numpy()
    print(f"{len(d)} analyses, {d['grb'].nunique()} GRBs used for training")
    model = {}
    preds = pd.DataFrame({"grb": d["grb"], "det": d["det"]})
    rows = []
    for tname, spec in TARGETS.items():
        cols = feature_cols(d, spec["prefix"])
        X = d[cols].to_numpy(float)
        y = spec["y"](d).to_numpy(float)
        p_r = cv_predict(lambda: Ridge(a.alpha), X, y, groups)
        rows.append(dict(target=tname, **report("ridge", y, p_r)))
        try:
            from sklearn.ensemble import GradientBoostingRegressor

            class GBR:
                def fit(self, X, y):
                    self.med = np.nanmedian(X, 0)
                    self.m = GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.03,
                                                       subsample=0.8, random_state=0)
                    self.m.fit(np.where(np.isnan(X), self.med, X), y)
                    return self

                def predict(self, X):
                    return self.m.predict(np.where(np.isnan(X), self.med, X))
            p_g = cv_predict(GBR, X, y, groups)
            rows.append(dict(target=tname, **report("gbr", y, p_g)))
            preds[f"{tname}_gbr"] = 10 ** p_g
        except ImportError:
            pass
        rows.append(dict(target=tname, **report("constant (median)", y, np.full_like(y, np.median(y)))))
        if tname == "fw":
            base = d["usr_log_ml_width"].to_numpy(float)
            ok = np.isfinite(base)
            r = report("current ML width", y[ok], base[ok])
            r["n"] = int(ok.sum())
            rows.append(dict(target=tname, **r))
        preds[f"{tname}_true"] = 10 ** y
        preds[f"{tname}_ridge"] = 10 ** p_r
        model[tname] = Ridge(a.alpha).fit(X, y).to_json(cols)
        coef = sorted(zip(cols, model[tname]["w"]), key=lambda c: -abs(c[1]))[:6]
        print(f"  {tname}: main ridge features " + ", ".join(f"{c}={w:+.2f}" for c, w in coef))
    # final gradient-boosting models on all the data (used by --fit learned)
    try:
        import pickle

        import sklearn
        from sklearn.ensemble import GradientBoostingRegressor
        final = dict(sklearn_version=sklearn.__version__, n_train=len(d), n_grb=int(d["grb"].nunique()))
        for tname, spec in TARGETS.items():
            cols = feature_cols(d, spec["prefix"])
            X = d[cols].to_numpy(float)
            y = spec["y"](d).to_numpy(float)
            med = np.nanmedian(X, 0)
            m = GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.03,
                                          subsample=0.8, random_state=0)
            m.fit(np.where(np.isnan(X), med, X), y)
            final[tname] = dict(cols=[c[len(spec["prefix"]):] for c in cols], prefix=spec["prefix"],
                                med=med, model=m)
        with open(a.model_out, "wb") as f:
            pickle.dump(final, f)
        print("gradient-boosting models ->", a.model_out)
    except ImportError:
        print("sklearn not available: gradient-boosting models not saved")
    tab = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    model["info"] = dict(n_train=len(d), n_grb=int(d["grb"].nunique()), cv=tab.to_dict("records"))
    with open(a.out, "w") as f:
        json.dump(model, f, indent=1)
    if a.pred_out:
        preds.to_csv(a.pred_out, index=False)
    print("model ->", a.out)


if __name__ == "__main__":
    main()
