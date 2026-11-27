"""End-to-end demo on SYNTHETIC data - every idea of the blueprint, one step at a time.

    python examples/run_demo.py            -> examples/output/results.md + figures

1. Customer layer: one sub-model per data source (financial statements with IPW; qualitative questionnaire + tax + related parties).
2. Loan layer: stacking of out-of-fold sub-model risk + loan characteristics, compared with simpler ways of combining.
3. Bounded influence of the subjective (qualitative) sub-model: interaction + monotone constraints + cap on its contribution.
4. Rank score 0-100 with integer thresholds; three-zone scenario chosen on a risk-appetite grid.
5. Hard (knockout) rules found by scanning signals; evaluated on the files they would actually change.
6. Segment fairness (calibration + decisions).
7. Why sub-models are split by data refresh frequency: stale inputs cost discrimination.
"""
from __future__ import annotations

import os, sys, time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from sme_scoring import (LeafLRModel, Rule, ScoreMap, decide, fairness_table, gini, ipw_weights, logit, make_customers, make_loans,  # noqa: E402
                         scan_knockouts, scenario_grid)

OUT = os.path.join(HERE, "output"); os.makedirs(OUT, exist_ok=True)
TEAL, GREY, RED, LIGHT = "#006B68", "#9AA5A4", "#C0504D", "#7FB5B3"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
T0 = time.time(); MD = []
log = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def md_table(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    cell = lambda c, v: (fmt[c](v) if c in fmt and pd.notna(v) else ("" if pd.isna(v) else (f"{v:.3f}" if isinstance(v, float) else str(v))))
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(c, v) for c, v in r.items()) + " |" for _, r in df.iterrows()]
    return "\n".join(lines)


pct = lambda d=1: (lambda v: f"{100 * v:.{d}f}%")
# =============================================================================== data
C = make_customers(); L = make_loans(C)
TRAIN_Y, OOT_Y = [2021, 2022, 2023], 2024
C["sample"] = np.where(C.year.isin(TRAIN_Y), "OOF", np.where(C.year == OOT_Y, "OOT", "LATER"))
for c in ("sector", "size"): C[c] = C[c].astype("category")
FIN = ["current_ratio", "debt_to_assets", "operating_margin", "interest_to_revenue", "receivables_to_assets", "cfo_to_assets", "log_total_assets", "revenue_growth"]
QUAL = ["business_plan_q", "supply_stability_q", "market_volatility_q", "years_in_industry", "sector", "tax_enforcement_36m", "tax_debt_36m", "related_group_bad"]
log("data", C.shape, L.shape)

# =============================================================================== 1. customer layer
tr = C[C["sample"] == "OOF"].reset_index(drop=True)
sel_X = tr[["size", "sector", "bureau_max_group", "dpd_max_12m", "tax_debt_36m"]].assign(has_review=tr.has_review.astype(int))
w_fs = ipw_weights(tr.has_fs.values, sel_X)
F_tr = tr[tr.has_fs].reset_index(drop=True)
fin = LeafLRModel(FIN).fit(F_tr, F_tr.default_12m.values, F_tr.customer_id.values, w=w_fs, year=F_tr.year.values)
Q_tr = tr[tr.has_review].reset_index(drop=True)
qual = LeafLRModel(QUAL).fit(Q_tr, Q_tr.default_12m.values, Q_tr.customer_id.values, year=Q_tr.year.values)
qual_off = LeafLRModel(QUAL + ["officer_repayment_q"]).fit(Q_tr, Q_tr.default_12m.values, Q_tr.customer_id.values, year=Q_tr.year.values)
oot = C[C["sample"] == "OOT"]
rows = []
for name, m, data, sub in (("Financial (IPW)", fin, F_tr, lambda d: d[d.has_fs]), ("Qualitative", qual, Q_tr, lambda d: d[d.has_review]),
                           ("Qualitative + officer-rated repayment source", qual_off, Q_tr, lambda d: d[d.has_review])):
    o = sub(oot); rows.append({"sub-model": name, "Gini dev (OOF)": gini(data.default_12m, m.oof_), "Gini OOT": gini(o.default_12m, m.predict(o)), "n features": len(m.features)})
T1 = pd.DataFrame(rows)
off_share = (Q_tr.officer_repayment_q == 1).mean()
MD += ["## 1. Customer layer - one sub-model per data source", md_table(T1),
       f"The officer-rated repayment source gives the best grade to {pct(0)(off_share)} of customers. It adds discrimination, but it is the answer most exposed to "
       "optimistic scoring, so the blueprint moves it out of the model into decision rules (grade >= 3: knockout candidate, grade 2: tighten)."]
log("customer layer done")

# point-in-time sub-model risk for loans (out-of-fold for the training years -> no label leakage into the loan layer)
key = lambda d: list(zip(d.customer_id, d.year))
fin_map = dict(zip(key(F_tr), logit(fin.oof_))); qual_map = dict(zip(key(Q_tr), logit(qual.oof_)))
L = L[L.loan_year.isin([2022, 2023, 2024])].reset_index(drop=True)
lk = list(zip(L.customer_id, L.info_year))
L["fin_logit"] = [fin_map.get(k, np.nan) for k in lk]; L["qual_logit"] = [qual_map.get(k, np.nan) for k in lk]
L["sample"] = np.where(L.loan_year == 2024, "OOT", "OOF")
for c in ("product", "purpose", "revolving", "sector", "size"): L[c] = L[c].astype("category")
LOAN = ["log_amount", "amount_to_existing_debt", "product", "purpose", "revolving", "new_to_bank", "n_loans_year"]
y = L.default_window.values; isT = (L["sample"] == "OOF").values; isO = ~isT
Ltr = L[isT].reset_index(drop=True); Loot = L[isO].reset_index(drop=True)

# =============================================================================== 2-3. loan layer: ways of combining + bounded qualitative influence
res = []
avg = np.nanmean(np.c_[L.fin_logit.fillna(L.fin_logit.mean()), L.qual_logit.fillna(L.qual_logit.mean())], axis=1)
res.append({"method": "Average of sub-model logits", "Gini OOF": gini(y[isT], avg[isT]), "Gini OOT": gini(y[isO], avg[isO])})
lo = LeafLRModel(LOAN).fit(Ltr, Ltr.default_window.values, Ltr.customer_id.values, year=Ltr.loan_year.values)
res.append({"method": "Loan characteristics only", "Gini OOF": gini(Ltr.default_window, lo.oof_), "Gini OOT": gini(Loot.default_window, lo.predict(Loot))})
Xb = L[["fin_logit", "qual_logit"] + LOAN].assign(fin_na=L.fin_logit.isna(), qual_na=L.qual_logit.isna())
for c in ("product", "purpose", "revolving"): Xb[c] = Xb[c].astype(str)
Xlr = pd.get_dummies(Xb.fillna(0), drop_first=True).astype(float)
lr = LogisticRegression(C=0.3, max_iter=4000).fit(Xlr[isT], y[isT])
res.append({"method": "Logistic-regression stacking", "Gini OOF": np.nan, "Gini OOT": gini(y[isO], lr.predict_proba(Xlr[isO])[:, 1])})
STACK = ["fin_logit", "qual_logit"] + LOAN
models = {"free": LeafLRModel(STACK)}
for cap in (0.25, 0.5):
    models[f"cap{cap}"] = LeafLRModel(STACK, capped_feature="qual_logit", cap=cap)
for k, m in models.items():
    m.fit(Ltr, Ltr.default_window.values, Ltr.customer_id.values, year=Ltr.loan_year.values); log("loan model", k)
q10, q90 = np.nanquantile(Ltr.qual_logit, [0.1, 0.9]); hasq = Loot.qual_logit.notna().values
swing = {}
for k, m in models.items():
    ref = ScoreMap(m.oof_)
    sg, sb = ref(m.predict(Loot.assign(qual_logit=np.where(hasq, q10, np.nan)))), ref(m.predict(Loot.assign(qual_logit=np.where(hasq, q90, np.nan))))
    s0 = ref(m.predict(Loot)); k_app = np.quantile(ref(m.oof_), 0.58)
    d = (sg - sb)[hasq]
    swing[k] = {"median shift": np.median(d), "max shift": d.max(), "to APPROVE if best-rated": ((s0 < k_app) & (sg >= k_app))[hasq].mean()}
    lab = {"free": "Leaf-LR stacking (qualitative unconstrained)", "cap0.25": "Leaf-LR stacking, qualitative capped +/-0.25 (CHOSEN)", "cap0.5": "Leaf-LR stacking, qualitative capped +/-0.5"}[k]
    res.append({"method": lab, "Gini OOF": gini(Ltr.default_window, m.oof_), "Gini OOT": gini(Loot.default_window, m.predict(Loot)), **swing[k]})
R2 = pd.DataFrame(res)
MD += ["## 2-3. Loan layer - stacking and bounded qualitative influence",
       "Score shift = how many score points the loan score moves when only the qualitative sub-model goes from its 10% worst to its 10% best value.",
       md_table(R2, {"to APPROVE if best-rated": pct(0), "median shift": lambda v: f"{v:.0f}", "max shift": lambda v: f"{v:.0f}"})]
# shrinking the INPUT does nothing to a tree model (monotone transform) - verified
shr = LeafLRModel(STACK, seed=42); Lsh = Ltr.assign(qual_logit=np.nanmedian(Ltr.qual_logit) + 0.5 * (Ltr.qual_logit - np.nanmedian(Ltr.qual_logit)))
shr.fit(Lsh, Lsh.default_window.values, Lsh.customer_id.values, year=Lsh.loan_year.values)
same = np.allclose(shr.oof_, models["free"].oof_)
MD += [f"Check: shrinking the qualitative input towards its median and retraining gives {'identical' if same else 'different'} predictions - trees only see the order "
       "of values, so influence has to be bounded on the *contribution*, not on the input."]

# =============================================================================== 4. score + scenario
M = models["cap0.25"]
L["risk"] = np.where(isT, pd.Series(M.oof_, index=np.where(isT)[0]).reindex(range(len(L))).values, np.nan)
L.loc[isO, "risk"] = M.predict(Loot)
base = y[isT].mean()
ta, td = scenario_grid(L.risk.values[isT], y[isT], max_bad_rate_approve=0.30 * base, max_good_declined=0.30)
SM = ScoreMap(M.oof_, anchors=[ta, td]); KA, KD = SM.anchor_scores[ta], SM.anchor_scores[td]
L["score"] = SM(L.risk.values)
MD += ["## 4. Rank score and three-zone scenario",
       f"Scenario 'cautious': bad rate in APPROVE <= 30% of the portfolio bad rate, <= 30% of good customers declined, smallest REFER zone. "
       f"Thresholds anchored on integer scores: **APPROVE if score >= {KA}, DECLINE if score < {KD}** (identical to the underlying risk thresholds)."]

# =============================================================================== 5. hard rules
zone = np.select([L.score >= KA, L.score < KD], ["APPROVE", "DECLINE"], "REFER")
CAND = [Rule("K1", "Currently past due (any days)", "dpd_now", ">=", 1), Rule("K2", "Past due >= 30 days in last 12 months", "dpd_max_12m", ">=", 30),
        Rule("K3", "Bureau worst grade >= 3 (non-performing elsewhere)", "bureau_max_group", ">=", 3), Rule("K4", "Bureau worst grade >= 2", "bureau_max_group", ">=", 2),
        Rule("K5", "Tax enforcement in 36 months", "tax_enforcement_36m", ">=", 1), Rule("K6", "Tax debt in 36 months", "tax_debt_36m", ">=", 1),
        Rule("K7", "Officer-rated repayment source >= 3", "officer_repayment_q", ">=", 3), Rule("K8", "Related group has a bad customer", "related_group_bad", ">=", 1)]
SCAN = scan_knockouts(L, y, zone, L["sample"].values, CAND)
HARD = [r for r in CAND if SCAN.set_index("rule").loc[r.code, "verdict"] == "KNOCKOUT"]
TIGHT = [Rule("T1", "Officer-rated repayment source = 2", "officer_repayment_q", "==", 2)]
imp = []
for nm, hr, tg in (("score only", [], []), ("+ hard rules", HARD, []), ("+ hard rules + tighten", HARD, TIGHT)):
    D = decide(L, L.score.values, KA, KD, hr, tg)
    for s in ("OOF", "OOT"):
        m = (L["sample"] == s).values; dd = D.decision.values[m]; yy = y[m]
        imp.append({"layer": nm, "sample": s, "APPROVE": (dd == "APPROVE").mean(), "bad rate APPROVE": yy[dd == "APPROVE"].mean(),
                    "DECLINE": (dd == "DECLINE").mean(), "bad rate DECLINE": yy[dd == "DECLINE"].mean(), "defaults let through": yy[dd == "APPROVE"].sum() / yy.sum()})
L["decision"] = D.decision.values
MD += ["## 5. Hard (knockout) rules", "Candidates are scanned; the decisive numbers are measured on the files a rule would actually change (not already DECLINE).",
       md_table(SCAN, {c: pct(1) for c in ("bad_rate", "wilson_low", "bad_rate_OOF", "bad_rate_OOT", "already_declined", "bad_rate_changed")}),
       f"Adopted knockouts: {', '.join(r.code for r in HARD) or 'none'}; tighten rule T1 (officer grade 2: APPROVE -> REFER).",
       md_table(pd.DataFrame(imp), {c: pct(1) for c in ("APPROVE", "bad rate APPROVE", "DECLINE", "bad rate DECLINE", "defaults let through")})]

# =============================================================================== 6. fairness
L["segment"] = L["size"].astype(str); L["new_customer"] = np.where(L.new_to_bank == 1, "new", "existing")
FT = fairness_table(L, ["sector", "segment", "product", "new_customer"], "default_window", "risk", "sample", "decision")
MD += ["## 6. Segment fairness", "Flagged = relative O/E outside [0.8, 1.2] with p < 0.05 in BOTH samples.",
       md_table(FT[["dimension", "group", "n", "bad_rate", "rel_OE_OOF", "rel_OE_OOT", "approve_rate", "bad_rate_in_approve", "good_declined", "flag"]],
                {c: pct(1) for c in ("bad_rate", "approve_rate", "bad_rate_in_approve", "good_declined")})]

# =============================================================================== 7. refresh frequency
stale = Loot.copy(); sk = list(zip(stale.customer_id, stale.info_year - 1))
stale["fin_logit"] = [fin_map.get(k, np.nan) for k in sk]; stale["qual_logit"] = [qual_map.get(k, np.nan) for k in sk]
g_fresh, g_stale = gini(Loot.default_window, M.predict(Loot)), gini(stale.default_window, M.predict(stale))
MD += ["## 7. Refresh frequency", f"Loan-layer Gini OOT with sub-model inputs from the latest year: **{g_fresh:.3f}**; with inputs one year older: **{g_stale:.3f}**. "
       "Each data source has its own natural refresh cycle (annual statements, per-review questionnaire, monthly bureau, daily behaviour); keeping one sub-model per "
       "source lets each be re-scored and retrained on its own cadence, with a staleness rule (e.g. treat a sub-score older than 24 months as missing)."]

# =============================================================================== figures
fig, ax = plt.subplots(figsize=(7.5, 3.2)); R2s = R2.dropna(subset=["Gini OOT"])
cols = [TEAL if "CHOSEN" in s else GREY for s in R2s.method]
ax.barh(range(len(R2s)), R2s["Gini OOT"], color=cols); ax.set_yticks(range(len(R2s))); ax.set_yticklabels(R2s.method, fontsize=8); ax.invert_yaxis()
ax.set_xlabel("Gini, out-of-time"); plt.tight_layout(); plt.savefig(os.path.join(OUT, "combination_methods.png"), dpi=160); plt.close()
fig, ax = plt.subplots(figsize=(6, 3.2)); S2 = R2.dropna(subset=["max shift"])
for _, r in S2.iterrows():
    ch = "CHOSEN" in r.method; ax.scatter(r["max shift"], r["Gini OOT"], s=60 if ch else 35, color=TEAL if ch else (RED if "unconstrained" in r.method else GREY), zorder=3)
    ax.annotate(r.method.split(", ")[-1].replace("Leaf-LR stacking ", "").replace(" (CHOSEN)", " - chosen"), (r["max shift"] + 1, r["Gini OOT"]), fontsize=7.5)
ax.set_xlabel("Max score shift caused by the qualitative sub-model"); ax.set_ylabel("Gini OOT"); plt.tight_layout()
plt.savefig(os.path.join(OUT, "bounded_influence.png"), dpi=160); plt.close()
fig, ax = plt.subplots(figsize=(6.5, 3)); bins = np.arange(0, 101, 5)
ax.hist(L.score[(y == 0) & isO], bins, density=True, color=GREY, alpha=0.8, label="good"); ax.hist(L.score[(y == 1) & isO], bins, density=True, color=RED, alpha=0.7, label="default")
ax.axvline(KD, color="k", lw=0.8, ls="--"); ax.axvline(KA, color="k", lw=0.8, ls="--"); ax.set_xlabel("Loan score (0-100, high = low risk)"); ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "score_distribution.png"), dpi=160); plt.close()
MD += ["## Figures", "![combination](combination_methods.png)", "![bounded influence](bounded_influence.png)", "![scores](score_distribution.png)"]
open(os.path.join(OUT, "results.md"), "w", encoding="utf-8").write("# Demo results (synthetic data)\n\nAll numbers below come from randomly generated data and only illustrate the method.\n\n" + "\n\n".join(MD) + "\n")
log("done ->", os.path.join(OUT, "results.md"))
