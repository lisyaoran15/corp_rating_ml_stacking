# 04 · Calibrated models and a rank score users can trust

## Model recipe (`LeafLRModel`)

1. **Shallow XGBoost** with a conservative fixed configuration (depth 3, learning rate 0.05, subsampling, L2 = 5). The number of trees is chosen by early stopping inside grouped 5-fold CV.
2. **Leaf one-hot + logistic regression.** Each row is represented by the leaves it falls in; an L2 logistic regression re-weights them. Probabilities are better calibrated than raw boosting scores, and each leaf's contribution stays readable.
3. **Cross-fitting.** The regularisation `C` is chosen on cross-fitted log-loss; out-of-fold predictions are what the next layer and the evaluation use.
4. **Through-the-cycle anchor.** A constant shift δ on the logit makes the mean predicted risk equal to the average yearly default rate of the development years (not of the latest year).

## Selection bias: inverse-propensity weights

Financial statements tend to exist for customers who were reviewed more – often the riskier ones. Training only on that subset biases the model toward a riskier world. `ipw_weights` estimates P(has statements | observed attributes) out-of-fold and weights each training row by 1 / P (clipped). Check effective sample size and the weighted bad rate against the population; IPW cannot fix bias that observed attributes do not explain (e.g. no data on rejected applications).

## Do not show probabilities – show a rank score

Sub-model probabilities are anchored to different populations (e.g. all customers with ratios vs only those with statements), so a user reading one as "the" probability of default will be wrong. The blueprint shows a **0–100 rank score per model**:

* score ≈ 100 × share of a reference sample (development, out-of-fold) that is riskier; high = low risk;
* computed by linear interpolation on 1,001 quantile knots of the logit;
* **decision thresholds are anchored exactly on integers** (piecewise-linear adjustment, < 0.5 point deviation), so "score ≥ 60" is *identical* to "risk < threshold" – rules can be written in scores, in configuration, without approximation (`ScoreMap(reference, anchors=[...])`).

Probabilities are still stored (hidden columns) for audit and monitoring.

## Evaluation checklist

| Aspect | Measures | Reference |
|---|---|---|
| Discrimination | Gini, KS, bootstrap CI by customer, Gini by year | OOT Gini ≥ development → no over-fit |
| Calibration | observed / expected overall, by year, by decile; Hosmer–Lemeshow; Jeffreys per decile | O/E within [0.8, 1.25] |
| Stability | PSI of scores and inputs | < 0.10 stable, > 0.25 review |
| Reproducibility | re-score with the deployment engine from raw inputs | max difference ≈ 0 |
| Challenger | a different algorithm on the same inputs | should not beat the model |
