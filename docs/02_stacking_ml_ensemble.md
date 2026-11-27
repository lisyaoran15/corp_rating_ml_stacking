# 02 · One sub-model per data source, stacked into a loan model

## Why an ensemble of sub-models

* **Different coverage.** Financial statements exist for part of the portfolio, questionnaires for most reviewed customers, behaviour only for existing customers. A single flat model either drops rows or lets imputation dominate.
* **Different owners and life cycles.** The statement model changes when accounting formulas change; the questionnaire model changes when the form changes. Separate models can be versioned and validated separately.
* **Explainability.** "Financial strength: weak; qualitative: average; loan: large one-off" is something a credit officer can act on.

## How the stack is built

1. **Customer layer** – one model per source (`LeafLRModel`), trained on the rows where that source exists, with inverse-propensity weights when that subset is biased ([04](04_calibration_and_scores.md)).
2. **Out-of-fold, point-in-time scores** – for every customer-year in the training sample the sub-model score comes from the fold model that did not see it. Without this, the loan model learns from leaked labels and overstates the value of the sub-scores.
3. **Loan layer** – inputs are the sub-model *logits* plus loan characteristics (product, amount, amount relative to existing debt, purpose, revolving, new-to-bank, number of loans in the year). A missing sub-score stays missing: gradient boosting learns a separate branch instead of an imputed value.
4. Same calibration recipe as the sub-models (leaf LR + through-the-cycle anchor).

## Choosing how to combine

Compare, on the same out-of-time sample:

| Combination | What it shows |
|---|---|
| Use one sub-model directly / average of logits | how much the loan itself matters |
| Rule matrix (risk band × product) | the "traditional" baseline |
| Logistic-regression stacking | linear challenger, easy to explain |
| Gradient-boosting stacking + leaf LR | non-linear, handles missingness and interactions |

On the synthetic demo, adding loan characteristics lifts Gini from ≈0.42 (average of sub-scores) to ≈0.53; LR and boosting stacks are within 0.01. Keep the runner-up as a **challenger** model in monitoring.

## Pitfalls met in practice

* **Presence leakage.** A flag such as "has a financial score" can be strongly correlated with the outcome for process reasons (risky customers are reviewed more). Test the AUC of presence flags against the label before using them.
* **Source leakage through derived features.** E.g. a size variable only available when statements were filed recently.
* **Monotonicity.** A tree stack may make a worse sub-score *lower* the loan risk in small regions. Check sensitivity (double the odds of a sub-score and count how many loans get safer); constrain monotonicity where it matters ([06](06_bounded_qualitative_influence.md)).
