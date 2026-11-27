# Corporates Credit Scoring Blueprint

**A practical blueprint for loan-level credit decisioning for small and medium enterprises (Corporates), where every customer is described by several data sources that differ in coverage, quality and refresh frequency.**

This repository distils lessons from building an end-to-end Corporates loan scoring system at a commercial bank. **No bank data, model, number or internal system is included.** Every result below comes from a synthetic data generator (`corporate_scoring/synthetic.py`) that mimics the *structure* of the problem, not its values.

---

## Why Corporates scoring is different

Retail scoring usually has one rich, homogeneous data source per applicant. corporate lending does not:

| Data source | Typical coverage | Refreshed | Quirk |
|---|---|---|---|
| Financial statements | partial (smaller firms often have none) | yearly | riskier firms are reviewed more often, so the sample with statements is **biased** |
| Qualitative questionnaire filled by the loan officer | most reviewed customers | each credit review | subjective, prone to **optimistic answers** |
| Tax / related-party signals | broad | monthly | rare but severe events |
| Credit bureau | broad | monthly | captures defaults elsewhere |
| In-house behaviour (past due, balances) | existing customers | daily / monthly | strongest short-term signal |
| The loan being requested | every application | per application | product, amount, purpose, revolving… |

A single model over all of this ends up dominated by whichever source is most complete, and hard to maintain when one source changes. The blueprint below is built around that observation.

## The ideas

| # | Idea | Doc |
|---|---|---|
| 1 | **Frame the problem in two layers** – a *customer* layer (how risky is this company?) and a *loan* layer (how risky is this company *with this loan*?), with labels defined for each layer | [01](docs/01_problem_framing.md) |
| 2 | **One sub-model per data source, stacked into a loan model** (ML ensemble). Sub-model scores are passed out-of-fold and point-in-time, so the loan model never sees leaked labels; missing sub-scores are handled natively | [02](docs/02_stacking_ml_ensemble.md) |
| 3 | **Split sub-models by how often their data is generated** – annual statements, per-review questionnaires, monthly bureau, daily behaviour – so each can be refreshed and retrained on its own cycle, with staleness rules | [03](docs/03_split_by_refresh_frequency.md) |
| 4 | **Calibrated, comparable outputs**: XGBoost → leaf one-hot → logistic regression (cross-fitted), inverse-propensity weights for biased samples, through-the-cycle anchoring, and a **0–100 rank score** whose decision thresholds sit exactly on integers. Users see scores, never raw probabilities | [04](docs/04_calibration_and_scores.md) |
| 5 | **Hard (knockout) rules as part of the system**, found by scanning signals and judged on the applications they would actually change | [05](docs/05_hard_rules.md) |
| 6 | **Bound the influence of subjective inputs**: interaction + monotone constraints and a cap on the qualitative sub-model's contribution | [06](docs/06_bounded_qualitative_influence.md) |
| 7 | **Fairness for companies**: segment calibration (relative O/E with significance in two samples) plus decision-level checks | [07](docs/07_fairness.md) |
| 8 | **Decision layer and governance**: risk-appetite scenarios, tighten / relax rules derived in the zone they act on, a single hash-protected config bundle, tests, monitoring | [08](docs/08_decision_layer_governance.md) |

## Architecture

```mermaid
flowchart LR
  subgraph S[Data sources]
    FS[Financial statements<br/>yearly]
    Q[Questionnaire + tax + related parties<br/>per review]
    B[Credit bureau<br/>monthly]
    BH[In-house behaviour<br/>daily / monthly]
    LN[Loan application]
  end
  subgraph C1[Customer layer]
    F[Financial sub-model<br/>IPW]
    QM[Qualitative sub-model]
    BM[Bureau sub-model<br/>phase 2]
    HM[Behaviour sub-model<br/>phase 2]
  end
  FS --> F
  Q --> QM
  B -.-> BM
  BH -.-> HM
  F --> FAC
  QM -- "bounded ±cap" --> FAC
  BM -.-> FAC
  HM -.-> FAC
  LN --> FAC[Loan model<br/>stacking]
  FAC --> SC[Score 0–100]
  B --> HR
  BH --> HR
  Q --> HR
  HR[Hard rules<br/>auto-DECLINE] --> DEC
  SC --> DEC[Zones + tighten rules<br/>APPROVE / REFER / DECLINE]
```

## Results on synthetic data

`python examples/run_demo.py` runs every step and writes [`examples/output/results.md`](examples/output/results.md). Highlights (synthetic, illustrative only):

| What | Result |
|---|---|
| Averaging sub-model scores vs **stacking with loan characteristics** | Gini OOT 0.42 → 0.53–0.54 |
| Qualitative sub-model **unconstrained vs capped ±0.25** | max score shift it can cause 69 → 26 points; best-rated questionnaire lifts 28% → 12% of files into APPROVE; Gini 0.532 → 0.528 |
| **Shrinking the qualitative input** and retraining | identical predictions – trees only see order, so bound the *contribution* |
| Hard-rule scan | 4 of 8 candidate signals qualify as knockouts (bad rate ≥ 25%, stable in both samples) |
| **Stale inputs** (sub-scores one year older) | Gini OOT 0.53 → 0.46 – the case for refresh-frequency-aware design |

On this synthetic data logistic-regression stacking and leaf-LR stacking are within 0.01 Gini; the leaf-LR variant is used because it handles missing sub-scores and interactions natively and supports the influence cap.

<p align="center"><img src="examples/output/bounded_influence.png" width="460"> <img src="examples/output/score_distribution.png" width="460"></p>

## Repository layout

```
corporate_scoring/
  synthetic.py   synthetic customers (5 snapshots) and loans – structure only, random values
  modelling.py   LeafLRModel (XGBoost + leaf LR + TTC, optional capped feature), ipw_weights, ScoreMap
  decision.py    Rule, decide(), scenario_grid(), scan_knockouts()
  fairness.py    fairness_table()
examples/run_demo.py   end-to-end walk-through
docs/                  one note per idea
tests/                 unit tests for the key guarantees
```

## Quick start

```bash
pip install -r requirements.txt
python examples/run_demo.py      # ~2 minutes on a laptop
python -m pytest -q tests        # or: python tests/test_core.py
```

## Disclaimer

This is a methodological blueprint, not a production credit model. The synthetic generator, thresholds and rules are illustrative. Adapting any of this to real lending requires your institution's data, validation, governance and regulatory approval.

## License

MIT – see [LICENSE](LICENSE).
