"""Synthetic SME lending data.

Everything here is randomly generated. The generator mimics the *structure* of a real corporate-lending
portfolio (several data sources with different coverage and refresh frequency, selection bias in which
customers have full financial statements, a subjective questionnaire that loan officers tend to fill in
optimistically, loan-level characteristics), not any real numbers.

Two tables are produced:

* ``customers`` - one row per customer x year-end snapshot (the customer layer).
* ``loans``     - one row per loan application granted in year Y (the loan / facility layer).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SECTORS = ["agriculture", "manufacturing", "construction", "trade", "transport", "services"]
SECTOR_RISK = {"agriculture": 0.2, "manufacturing": -0.1, "construction": 0.45, "trade": 0.1, "transport": 0.05, "services": -0.2}
PRODUCTS = {"ST_ONE_OFF": 0.55, "ST_REVOLVING": 0.1, "MT_TERM": -0.45, "LT_TERM": -0.6, "OVERDRAFT": -0.7}
PURPOSES = ["working_capital", "equipment", "construction_works", "trade_finance", "refinancing"]


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def make_customers(n_customers: int = 8000, years=(2021, 2022, 2023, 2024, 2025), seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cid = np.arange(n_customers)
    sector = rng.choice(SECTORS, n_customers, p=[0.08, 0.22, 0.14, 0.34, 0.07, 0.15])
    size = rng.choice(["small", "medium", "large"], n_customers, p=[0.6, 0.32, 0.08])
    base = rng.normal(0, 1, n_customers) + np.vectorize(SECTOR_RISK.get)(sector) - 0.35 * (size == "large")
    rows = []
    for y in years:
        z = base + rng.normal(0, 0.55, n_customers) + {2021: -0.1, 2022: 0.1, 2023: 0.15, 2024: 0.0, 2025: -0.05}.get(y, 0)  # latent risk drifts
        d = pd.DataFrame({"customer_id": cid, "year": y, "sector": sector, "size": size, "z": z})
        # --- financial statements (annual): only part of the portfolio files full statements, and riskier firms are reviewed (and file) more often
        d["has_fs"] = rng.random(n_customers) < _sigmoid(-0.3 + 0.6 * z + 0.8 * (size != "small"))
        d["current_ratio"] = np.exp(0.3 - 0.35 * z + rng.normal(0, 0.45, n_customers))
        d["debt_to_assets"] = _sigmoid(0.1 + 0.6 * z + rng.normal(0, 0.8, n_customers))
        d["operating_margin"] = 0.06 - 0.04 * z + rng.normal(0, 0.06, n_customers)
        d["interest_to_revenue"] = np.clip(0.02 + 0.015 * z + rng.normal(0, 0.02, n_customers), 0, None)
        d["receivables_to_assets"] = _sigmoid(-0.8 + 0.35 * z + rng.normal(0, 0.7, n_customers))
        d["cfo_to_assets"] = 0.05 - 0.05 * z + rng.normal(0, 0.08, n_customers)
        d["log_total_assets"] = 23 + 1.2 * (size == "medium") + 2.5 * (size == "large") + rng.normal(0, 0.8, n_customers)
        d["revenue_growth"] = -0.05 * z + rng.normal(0.05, 0.25, n_customers)
        fin_cols = ["current_ratio", "debt_to_assets", "operating_margin", "interest_to_revenue", "receivables_to_assets", "cfo_to_assets",
                    "log_total_assets", "revenue_growth"]
        d.loc[~d.has_fs, fin_cols] = np.nan
        # --- qualitative questionnaire (refreshed at each credit review) + tax / related-party signals
        d["has_review"] = rng.random(n_customers) < 0.75
        q = lambda w, noise: np.clip(np.round(1.6 + w * z + rng.normal(0, noise, n_customers)), 1, 5)
        d["business_plan_q"] = q(0.55, 0.8)
        d["supply_stability_q"] = q(0.35, 0.9)
        d["market_volatility_q"] = q(0.30, 0.9)
        d["years_in_industry"] = np.clip(rng.gamma(3, 4, n_customers) - 2 * z, 0, 60).round()
        # officer-assessed repayment source: answered optimistically - most firms get the best grade regardless of risk
        d["officer_repayment_q"] = np.where(rng.random(n_customers) < 0.88, 1, np.clip(np.round(2 + 0.7 * z + rng.normal(0, 0.6, n_customers)), 2, 5))
        d["tax_enforcement_36m"] = rng.poisson(np.exp(-4.2 + 0.9 * z))
        d["tax_debt_36m"] = rng.poisson(np.exp(-2.3 + 0.5 * z))
        d["related_group_bad"] = (rng.random(n_customers) < _sigmoid(-4.5 + 0.8 * z)).astype(int)
        qual_cols = ["business_plan_q", "supply_stability_q", "market_volatility_q", "years_in_industry", "officer_repayment_q"]
        d.loc[~d.has_review, qual_cols] = np.nan
        # --- credit bureau and in-house behaviour (refreshed monthly / daily)
        d["bureau_max_group"] = np.clip(1 + (rng.random(n_customers) < _sigmoid(-4.0 + 1.0 * z)) + (rng.random(n_customers) < _sigmoid(-6.5 + 1.2 * z)) * 2, 1, 5)
        d["dpd_now"] = np.where(rng.random(n_customers) < _sigmoid(-5.2 + 1.3 * z), rng.integers(1, 80, n_customers), 0)
        d["dpd_max_12m"] = np.maximum(d.dpd_now, np.where(rng.random(n_customers) < _sigmoid(-3.6 + 1.1 * z), rng.integers(1, 120, n_customers), 0))
        # --- outcome: default (any month-end in the next 12 months)
        lin = -4.3 + 1.05 * z + 0.9 * (d.dpd_now > 0) + 0.5 * (d.dpd_max_12m >= 30) + 0.6 * (d.bureau_max_group >= 3) + 0.5 * (d.tax_enforcement_36m > 0)
        d["default_12m"] = (rng.random(n_customers) < _sigmoid(lin)).astype(int)
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def make_loans(customers: pd.DataFrame, seed: int = 11) -> pd.DataFrame:
    """Loans granted in year Y use customer information as of 31/12 of Y-1 (point in time).
    The loan label is a *customer* default in Y or Y+1, which mimics a loan system without approval dates."""
    rng = np.random.default_rng(seed)
    prev = customers.rename(columns={"year": "info_year"})
    nxt = customers[["customer_id", "year", "default_12m", "z"]].rename(columns={"default_12m": "def_next", "z": "z_next"})
    out = []
    for y in sorted(customers.year.unique())[1:]:
        c = prev[prev.info_year == y - 1].copy()
        c = c[(c.dpd_now <= 90)]                                             # customers already in default are not granted new loans
        borrow = rng.random(len(c)) < 0.45
        c = c[borrow]
        n = rng.choice([1, 1, 1, 2, 2, 3], len(c))
        c = c.loc[c.index.repeat(n)].copy()
        c["loan_year"] = y
        c["n_loans_year"] = c.groupby("customer_id").customer_id.transform("size")
        c["product"] = rng.choice(list(PRODUCTS), len(c), p=[0.3, 0.33, 0.17, 0.08, 0.12])
        c["purpose"] = rng.choice(PURPOSES, len(c), p=[0.45, 0.15, 0.12, 0.18, 0.10])
        c["revolving"] = np.where(c["product"].isin(["ST_REVOLVING", "OVERDRAFT"]), "Yes", "No")
        c["log_amount"] = c.log_total_assets.fillna(23.5) - 2.2 + rng.normal(0, 0.9, len(c))
        c["amount_to_existing_debt"] = np.exp(rng.normal(-0.4, 0.8, len(c)))
        c["new_to_bank"] = (rng.random(len(c)) < 0.3).astype(int)
        # loan characteristics carry their own risk, partly through interactions a linear stack cannot see
        amt = c.log_amount - 21.3
        loan_risk = (1.6 * np.vectorize(PRODUCTS.get)(c["product"]) + 0.5 * (c.purpose == "construction_works") + 0.35 * amt + 0.35 * (c.n_loans_year > 1)
                     + 0.6 * ((c["product"] == "ST_ONE_OFF") & (amt > 0.5)) - 0.5 * np.log(c.amount_to_existing_debt).clip(-2, 2) * (c.new_to_bank == 0)
                     + 0.45 * (c.new_to_bank == 1) * (c.z > 0.5))
        cur = nxt[nxt.year == y].set_index("customer_id"); fut = nxt[nxt.year == y + 1].set_index("customer_id")
        d_y = c.customer_id.map(cur.def_next).fillna(0).values
        # loan-specific risk adds to the customer's own 2-year default propensity
        p2 = _sigmoid(-4.1 + 0.95 * c.z.values + 0.9 * (c.dpd_now.values > 0) + 0.5 * (c.dpd_max_12m.values >= 30) + 0.6 * (c.bureau_max_group.values >= 3)
                      + 0.5 * (c.tax_enforcement_36m.values > 0) + loan_risk.values)
        c["default_window"] = ((d_y == 1) | (rng.random(len(c)) < p2)).astype(int)
        out.append(c)
    L = pd.concat(out, ignore_index=True)
    L["loan_id"] = np.arange(len(L))
    return L
