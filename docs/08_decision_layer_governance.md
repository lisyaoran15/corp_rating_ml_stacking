# 08 · Decision layer and governance

## Three zones from risk appetite (`scenario_grid`)

Grid-search pairs of thresholds (approve below t_a, decline from t_d) over risk percentiles. Each **scenario** is a set of constraints – maximum bad rate in APPROVE (set relative to the portfolio bad rate) and maximum share of good customers declined – and the objective is the **smallest REFER zone** (least manual work). Bootstrap by customer to get confidence bands on thresholds and zone shares. Typical set: *cautious* for the pilot, *balanced* and *growth* for later.

A **two-zone variant** (one threshold, no manual review) is also possible; it forces a visible trade-off: keeping the approve threshold declines every former REFER file, lowering it raises the bad rate in APPROVE.

## Tighten and relax rules

Segment rules (1–2 engine-readable dimensions) that move files between zones must be **derived on the scenario actually in use and evaluated in the zone they act on**:

* tighten (APPROVE → REFER): bad rate ≥ 2× the APPROVE zone in both samples, Wilson lower bound above the APPROVE zone;
* relax (DECLINE → REFER, never to APPROVE): bad rate ≤ APPROVE zone, upper bound ≤ portfolio bad rate, never for files with hard signals.

Rules derived under one scenario and applied under another typically act on tiny groups with wide confidence intervals – a classic validation finding.

## One bundle, hash-protected

Ship models (trees as JSON, calibration coefficients as JSON – no pickles), feature formulas, scope rules, hard rules, score map, thresholds and segment rules in **one configuration file** with a SHA-256 over its content. The engine refuses a bundle whose hash does not match, so no threshold can be edited silently. Keep previous bundles for rollback.

## Tests that matter

* engine output equals training predictions (re-scoring from raw inputs);
* golden regression file on anonymised samples;
* edge cases: out of scope, stale review, missing statements, each hard rule, missing rule data, each tighten rule;
* the bounded-influence guarantee (qualitative score can only move risk within the cap, in the right direction);
* no probability displayed to users.

## Monitoring

| Indicator | Frequency | Alert |
|---|---|---|
| PSI of score and inputs | monthly | > 0.10 watch, > 0.25 review |
| Zone shares vs scenario; hard-rule hit rates; missing rule data | monthly | ±5 pp; > 5% missing |
| Observed / expected by segment | quarterly | outside [0.8, 1.25] two quarters |
| Bad rate in APPROVE vs target | quarterly | > 125% of development |
| Share of files at the qualitative cap, by branch | quarterly | abnormal rise |
| Gini on matured loans | semi-annual | drop > 0.10 |

Roll out with a **parallel (shadow) run** before any automatic decision.
