# 03 · Split sub-models by how often their data is generated

## The idea

Group inputs not only by *what* they describe but by **how often new values appear**:

| Cadence | Source | Natural re-score | Natural retrain |
|---|---|---|---|
| Yearly | financial statements | when a new statement is filed | yearly, after the filing season |
| Per review | qualitative questionnaire, related parties | at each credit review | when the form or policy changes |
| Monthly | bureau, tax events | monthly batch | yearly |
| Daily / monthly | in-house behaviour (past due, balances, cash flows) | daily or monthly | semi-annually |
| Per application | the loan request | at application | with the loan model |

When all inputs live in one model, the slowest source sets the refresh cycle of everything, and a change in one form forces revalidating the whole model. One sub-model per cadence gives:

* **Independent re-scoring** – behaviour risk can move daily while the statement score stays fixed until the next filing.
* **Independent retraining and validation** – a new questionnaire version only touches the qualitative sub-model (and a re-fit of the light loan layer).
* **Explicit staleness rules** – a sub-score older than a limit (e.g. 24 months) is treated as missing and flagged, instead of silently dragging old information into a decision.
* **Phased roll-out** – fast-moving sources (bureau, behaviour) can be added later as new sub-models without touching the others (dashed boxes in the README diagram).

## Evidence on synthetic data

Feeding the loan model sub-scores that are one year older drops out-of-time Gini from ≈0.53 to ≈0.46. Information decays; the system should know the age of each input.

## Practical notes

* Version the stack as **MAJOR.MINOR.PATCH**: a changed sub-model forces a re-fit of the loan layer (MAJOR); threshold / rule changes are MINOR.
* Fast sources are also the best material for **hard rules** (current past due, bureau non-performing) – see [05](05_hard_rules.md).
