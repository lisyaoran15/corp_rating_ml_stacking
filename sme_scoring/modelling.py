"""Model building blocks used by every layer.

* ``LeafLRModel`` - shallow XGBoost -> one-hot of the leaves -> L2 logistic regression -> through-the-cycle shift.
  Cross-fitted (grouped by customer) so out-of-fold predictions can feed the next layer without leakage.
  Optional *capped group*: a feature that is forbidden to interact with others (XGBoost interaction constraints),
  forced to be monotone, and whose total log-odds contribution is centred and clipped to +/- cap.
* ``ipw_weights`` - inverse-propensity weights for samples that are only observed for part of the population.
* ``ScoreMap`` - risk -> 0-100 rank score against a reference sample, with decision thresholds anchored on integers.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder

EPS = 1e-9
logit = lambda p: np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
sigmoid = lambda z: 1 / (1 + np.exp(-z))
gini = lambda y, p, w=None: 2 * roc_auc_score(y, p, sample_weight=w) - 1

XGB_PARAMS = dict(learning_rate=0.05, max_depth=3, min_child_weight=5, subsample=0.8, colsample_bytree=0.6, reg_lambda=5.0,
                  tree_method="hist", enable_categorical=True, eval_metric="auc", verbosity=0)


def ipw_weights(selected: np.ndarray, X_all: pd.DataFrame, seed: int = 0, clip_q: float = 0.99) -> np.ndarray:
    """w = 1 / P(selected | X) for the selected rows (P estimated out-of-fold), clipped at the 99th percentile."""
    p = np.zeros(len(X_all))
    from sklearn.model_selection import StratifiedKFold
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X_all, selected):
        m = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, verbosity=0, enable_categorical=True).fit(X_all.iloc[a], selected[a])
        p[b] = m.predict_proba(X_all.iloc[b])[:, 1]
    w = 1 / np.maximum(p[selected], 0.02)
    return np.minimum(w, np.quantile(w, clip_q))


@dataclass
class LeafLRModel:
    features: list
    params: dict = field(default_factory=lambda: dict(XGB_PARAMS))
    capped_feature: str | None = None       # feature whose influence is bounded
    cap: float | None = None                # max |log-odds contribution| of that feature (after centring)
    c_grid: tuple = (0.001, 0.003, 0.01, 0.03)
    seed: int = 42

    # ------------------------------------------------------------------ helpers
    def _xgb_params(self):
        p = dict(self.params)
        if self.capped_feature:
            i = self.features.index(self.capped_feature)
            p["interaction_constraints"] = str([[i], [j for j in range(len(self.features)) if j != i]])
            p["monotone_constraints"] = "(" + ",".join("1" if f == self.capped_feature else "0" for f in self.features) + ")"
        return p

    @staticmethod
    def _leaves(m, X):
        return m.get_booster().predict(xgb.DMatrix(X, enable_categorical=True), pred_leaf=True).astype(int)

    def _capped_trees(self, m):
        if not self.capped_feature: return []
        df = m.get_booster().trees_to_dataframe(); sp = df[df.Feature != "Leaf"]
        used = sp.groupby("Tree").Feature.agg(set)
        return sorted(int(t) for t, s in used.items() if self.capped_feature in s)

    def _calibrate(self, m, X, y, w, C):
        L = self._leaves(m, X); enc = OneHotEncoder(handle_unknown="ignore").fit(L)
        lr = LogisticRegression(C=C, max_iter=5000).fit(enc.transform(L), y, sample_weight=w)
        cols = np.concatenate([[k] * len(c) for k, c in enumerate(enc.categories_)])
        mask = np.isin(cols, self._capped_trees(m))
        cal = {"enc": enc, "lr": lr, "mask": mask, "center": 0.0}
        cal["center"] = float(np.average(self._parts(m, cal, X)[1], weights=w)) if mask.any() else 0.0
        return cal

    def _parts(self, m, cal, X):
        Z = cal["enc"].transform(self._leaves(m, X)); coef = cal["lr"].coef_.ravel(); k = cal["mask"]
        return Z[:, ~k] @ coef[~k] + cal["lr"].intercept_[0], Z[:, k] @ coef[k]

    def _logit(self, m, cal, X):
        base, part = self._parts(m, cal, X); d = part - cal["center"]
        if self.cap is not None and cal["mask"].any(): d = np.clip(d, -self.cap, self.cap)
        return base + cal["center"] + d, part - cal["center"]

    # ------------------------------------------------------------------ public API
    def fit(self, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, w: np.ndarray | None = None, year: np.ndarray | None = None):
        """Cross-fitted fit. Returns self; out-of-fold risk in ``self.oof_``. ``year`` is used for the through-the-cycle anchor."""
        X = X[self.features]; y = np.asarray(y); w = np.ones(len(y)) if w is None else np.asarray(w, float)
        self.folds_ = list(StratifiedGroupKFold(5, shuffle=True, random_state=self.seed).split(X, y, groups))
        p = self._xgb_params(); its = []
        for a, b in self.folds_:
            m = xgb.XGBClassifier(n_estimators=1000, early_stopping_rounds=50, random_state=self.seed, **p)
            m.fit(X.iloc[a], y[a], sample_weight=w[a], eval_set=[(X.iloc[b], y[b])], verbose=False); its.append(m.best_iteration + 1)
        self.n_trees_ = max(int(np.mean(its)), 30)
        fold_models = [xgb.XGBClassifier(n_estimators=self.n_trees_, random_state=self.seed, **p).fit(X.iloc[a], y[a], sample_weight=w[a], verbose=False)
                       for a, b in self.folds_]
        best = None
        for C in self.c_grid:                                            # C chosen on cross-fitted log-loss (after capping)
            z = np.zeros(len(y))
            for (a, b), m in zip(self.folds_, fold_models): z[b] = self._logit(m, self._calibrate(m, X.iloc[a], y[a], w[a], C), X.iloc[b])[0]
            ll = log_loss(y, sigmoid(z), sample_weight=w)
            if best is None or ll < best[0]: best = (ll, C, z)
        _, self.C_, z_oof = best
        self.model_ = xgb.XGBClassifier(n_estimators=self.n_trees_, random_state=self.seed, **p).fit(X, y, sample_weight=w, verbose=False)
        self.cal_ = self._calibrate(self.model_, X, y, w, self.C_)
        # through-the-cycle anchor: mean predicted risk = average yearly default rate
        yr = np.zeros(len(y)) if year is None else np.asarray(year)
        self.ttc_ = float(np.mean([np.average(y[yr == t], weights=w[yr == t]) for t in np.unique(yr)]))
        self.delta_ = brentq(lambda d: np.mean([np.average(sigmoid(z_oof[yr == t] + d), weights=w[yr == t]) for t in np.unique(yr)]) - self.ttc_, -8, 8)
        self.oof_ = sigmoid(z_oof + self.delta_)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return sigmoid(self._logit(self.model_, self.cal_, X[self.features])[0] + self.delta_)

    def capped_contribution(self, X: pd.DataFrame) -> np.ndarray:
        """Log-odds contribution of the capped feature before clipping (centred) - for monitoring how often the cap binds."""
        return self._logit(self.model_, self.cal_, X[self.features])[1]


class ScoreMap:
    """0-100 rank score: ~ share of the reference sample that is riskier. Thresholds (risk levels) are anchored on integer scores,
    so 'score >= k' gives exactly the same decision as 'risk < threshold'."""

    def __init__(self, reference_risk: np.ndarray, anchors: list[float] = ()):
        x = np.sort(logit(np.asarray(reference_risk, float))); lv = np.linspace(0, 1, 1001)
        K = pd.DataFrame({"x": np.quantile(x, lv), "r": 100 * (1 - lv)}).groupby("x", as_index=False).r.mean()
        raw = lambda z: float(np.interp(z, K.x, K.r, left=100, right=0))
        A = sorted({(raw(logit(a)), round(raw(logit(a))), a) for a in anchors})
        rr = [0.0] + [r for r, _, _ in A] + [100.0]; ss = [0.0] + [float(k) for _, k, _ in A] + [100.0]
        K["s"] = np.interp(K.r, rr, ss)
        K = pd.concat([K[["x", "s"]], pd.DataFrame({"x": [logit(a) for _, _, a in A], "s": [float(k) for _, k, _ in A]})]).drop_duplicates("x").sort_values("x")
        self.kx, self.ks = K.x.values, K.s.values
        self.anchor_scores = {a: k for _, k, a in A}

    def __call__(self, risk) -> np.ndarray:
        r = np.asarray(risk, float)
        s = np.interp(logit(np.nan_to_num(r, nan=0.5)), self.kx, self.ks, left=100, right=0)
        return np.where(np.isnan(r), np.nan, np.floor(np.clip(s, 0, 100) + 1e-9))
