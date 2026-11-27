"""Decision layer: scenario thresholds, knockout (hard) rules, tighten rules, and the rule-candidate scan.

Order of evaluation for one application:
    scope -> HARD RULES (any hit => DECLINE) -> score zone (APPROVE / REFER / DECLINE) -> tighten (APPROVE -> REFER) -> relax (DECLINE -> REFER)
Missing inputs never trigger a rule; they produce a warning instead.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint


@dataclass
class Rule:
    code: str
    name: str
    field: str
    op: str
    value: float

    def hit(self, df: pd.DataFrame) -> np.ndarray:
        v = pd.to_numeric(df[self.field], errors="coerce")
        return {">=": v >= self.value, ">": v > self.value, "==": v == self.value, "<": v < self.value}[self.op].fillna(False).values

    def missing(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.field].isna().values


def decide(df: pd.DataFrame, score: np.ndarray, approve_from: int, decline_below: int, hard_rules=(), tighten=()):
    """Vectorised decision with reasons. Returns DataFrame[zone, decision, reason, warnings]."""
    zone = np.select([score >= approve_from, score < decline_below], ["APPROVE", "DECLINE"], "REFER")
    dec = zone.copy().astype(object); reason = np.array([""] * len(df), dtype=object); warn = np.array([""] * len(df), dtype=object)
    for r in tighten:
        h = r.hit(df) & (dec == "APPROVE"); dec[h] = "REFER"; reason[h] = "TIGHTEN " + r.code
    hr_hit = np.zeros(len(df), bool)
    for r in hard_rules:
        h = r.hit(df); hr_hit |= h
        reason[h] = np.where(reason[h] == "" , "HARD " + r.code, reason[h] + "," + r.code)
        m = r.missing(df); warn[m] = warn[m] + r.code + " not checkable; "
    dec[hr_hit] = "DECLINE"
    return pd.DataFrame({"zone": zone, "decision": dec, "reason": reason, "warnings": warn}, index=df.index)


def scenario_grid(risk: np.ndarray, y: np.ndarray, max_bad_rate_approve: float, max_good_declined: float):
    """Search (t_approve, t_decline) on risk percentiles: approve if risk < t_a, decline if risk >= t_d.
    Constraint: bad rate in APPROVE <= target and share of good customers declined <= limit; objective: smallest REFER zone."""
    T = np.unique(np.quantile(risk, np.arange(0.01, 1.0, 0.01))); best = None
    o = np.argsort(risk); r, yy = risk[o], y[o]; cb = np.r_[0, np.cumsum(yy)]; n = len(r); G = n - yy.sum()
    for i, ta in enumerate(T):
        na = np.searchsorted(r, ta); ba = cb[na]
        if na == 0 or ba / na > max_bad_rate_approve: continue
        for td in T[i:]:
            nd0 = np.searchsorted(r, td); nd = n - nd0; bd = cb[-1] - cb[nd0]
            if (nd - bd) / G > max_good_declined: continue
            refer = (n - na - nd) / n
            if best is None or refer < best[0] - 1e-12 or (abs(refer - best[0]) < 1e-12 and na > best[3]): best = (refer, ta, td, na)
            break                                                       # larger t_d only grows REFER
    return (best[1], best[2]) if best else (None, None)


def wilson_low(bad: int, n: int) -> float:
    return proportion_confint(bad, n, method="wilson")[0] if n else np.nan


def scan_knockouts(df: pd.DataFrame, y: np.ndarray, zone: np.ndarray, sample: np.ndarray, candidates: list[Rule],
                   min_n: int = 30, min_bad_rate: float = 0.25):
    """Evaluate knockout candidates. The decisive statistics are measured on applications the rule would actually CHANGE
    (those not already in DECLINE): a hard rule that only re-declines declined files is harmless but adds no value."""
    br = lambda m: y[m].mean() if m.any() else np.nan
    br_dec, br_ref = br(zone == "DECLINE"), br(zone == "REFER")
    rows = []
    for r in candidates:
        h = r.hit(df); ch = h & (zone != "DECLINE")
        oof, oot = h & (sample == "OOF"), h & (sample == "OOT")
        lo = wilson_low(int(y[h].sum()), int(h.sum()))
        stable = all(m.sum() < 10 or br(m) >= br_dec for m in (oof, oot))
        rows.append({"rule": r.code, "condition": f"{r.field} {r.op} {r.value:g}", "n": int(h.sum()), "bad_rate": br(h), "wilson_low": lo,
                     "bad_rate_OOF": br(oof), "bad_rate_OOT": br(oot), "already_declined": (zone[h] == "DECLINE").mean() if h.any() else np.nan,
                     "n_changed": int(ch.sum()), "bad_rate_changed": br(ch),
                     "verdict": "KNOCKOUT" if (h.sum() >= min_n and br(h) >= min_bad_rate and lo >= br_dec and stable) else
                                ("near (policy)" if (h.sum() >= min_n and br(h) >= br_dec and lo >= br_ref) else "monitor")})
    return pd.DataFrame(rows)
