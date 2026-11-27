"""Segment fairness for a credit model where no personal sensitive attributes exist (companies, not people).

Two complementary views:
1. Calibration fairness - relative O/E (observed / expected defaults in the group, divided by the overall O/E) with a
   z-test; a group is flagged only if it deviates (> 1.2 or < 0.8) significantly in BOTH the development and the out-of-time sample.
2. Decision fairness - approval rate, bad rate inside APPROVE and share of good customers declined, per group.
Different approval rates are fine when they track real risk; what is not fine is a group that is systematically over- or under-predicted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def relative_oe(y, p, mask):
    oe = y.sum() / p.sum(); O, E = y[mask].sum(), p[mask].sum(); v = (p[mask] * (1 - p[mask])).sum()
    z = (O - E * oe) / np.sqrt(v * oe) if v > 0 else 0.0
    return (O / E) / oe, 2 * (1 - norm.cdf(abs(z)))


def fairness_table(df: pd.DataFrame, dims: list[str], y: str, risk: str, sample: str, decision: str, min_n: int = 300) -> pd.DataFrame:
    rows = []
    for dim in dims:
        for g, part in df.groupby(dim):
            if len(part) < min_n: continue
            r = {"dimension": dim, "group": g, "n": len(part), "bad_rate": part[y].mean()}
            for s in ("OOF", "OOT"):
                t = df[df[sample] == s]; m = (t[dim] == g).values
                r[f"rel_OE_{s}"], r[f"p_{s}"] = relative_oe(t[y].values, t[risk].values, m) if m.sum() >= 100 else (np.nan, np.nan)
            ap = part[decision] == "APPROVE"; good = part[y] == 0
            r.update({"approve_rate": ap.mean(), "bad_rate_in_approve": part.loc[ap, y].mean(),
                      "good_declined": ((part[decision] == "DECLINE") & good).sum() / max(good.sum(), 1)})
            r["flag"] = (all(pd.notna(r[f"p_{s}"]) and r[f"p_{s}"] < 0.05 for s in ("OOF", "OOT"))
                         and (min(r["rel_OE_OOF"], r["rel_OE_OOT"]) > 1.2 or max(r["rel_OE_OOF"], r["rel_OE_OOT"]) < 0.8))
            rows.append(r)
    return pd.DataFrame(rows)
