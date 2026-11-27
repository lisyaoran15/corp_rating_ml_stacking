"""Unit tests for the key guarantees of the blueprint (synthetic data, runs in < 1 minute)."""
import os, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sme_scoring import LeafLRModel, Rule, ScoreMap, decide, make_customers, make_loans, sigmoid  # noqa: E402


def test_scoremap_anchors_are_exact():
    ref = sigmoid(np.random.default_rng(0).normal(-3, 1, 5000))
    t = float(np.quantile(ref, 0.4)); sm = ScoreMap(ref, anchors=[t]); k = sm.anchor_scores[t]
    assert sm(np.array([t * (1 - 1e-7)]))[0] >= k > sm(np.array([t * (1 + 1e-7)]))[0]
    s = sm(np.sort(ref)); assert (np.diff(s) <= 0).all() and s.min() >= 0 and s.max() <= 100


def test_hard_rule_overrides_score_and_missing_warns():
    df = pd.DataFrame({"dpd_now": [5, 0, np.nan]})
    out = decide(df, np.array([95, 95, 95]), 60, 30, hard_rules=[Rule("K1", "past due", "dpd_now", ">=", 1)])
    assert list(out.decision) == ["DECLINE", "APPROVE", "APPROVE"] and "K1" in out.warnings[2]


def test_capped_feature_bounded_and_monotone():
    C = make_customers(n_customers=2500, years=(2021, 2022, 2023)); L = make_loans(C)
    L = L.assign(q=L.business_plan_q, product=L["product"].astype("category"))   # q: questionnaire grade, higher = worse
    feats = ["q", "log_amount", "product", "n_loans_year"]
    m = LeafLRModel(feats, capped_feature="q", cap=0.25).fit(L, L.default_window.values, L.customer_id.values, year=L.loan_year.values)
    base = L.head(200)
    lo = np.array([np.log(m.predict(base.assign(q=v)) / (1 - m.predict(base.assign(q=v)))) for v in (1, 2, 3, 4, 5)])
    assert (np.diff(lo, axis=0) >= -1e-9).all()                     # worse answer never lowers risk
    assert (lo.max(axis=0) - lo.min(axis=0) <= 0.5 + 1e-9).all()     # at most 2 x cap


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("PASS", n)
