# 06 · Bounding the influence of subjective inputs

## The problem

The qualitative sub-model is built on answers given by the loan officer who also originates the loan. Typical symptoms:

* one "repayment source" question gets the best grade for the large majority of customers – even among the weakest financials (88% in the synthetic data);
* in the loan model, the qualitative score interacts freely with loan features, so a nicer questionnaire can move a file across the approval threshold.

On the synthetic data, moving only the qualitative score from its 10% worst to its 10% best value moves the loan score by up to **69 points**, and lifts **28%** of non-approved files into APPROVE.

## What does *not* work: shrinking the input

"Pull the qualitative score toward its median before feeding it in" is a monotone transform. Tree models only use the order of values, so the retrained model is **identical** (verified in the demo). Influence must be limited on the **contribution**, not on the input.

## Options compared

| Option | How | Trade-off |
|---|---|---|
| C1 – core model + fixed notches | loan model without the qualitative score; add ±k points by qualitative tercile | easiest to explain; steps at tercile borders; loses some discrimination |
| **C2 – constrained model + cap** | the qualitative score may not interact with other features (XGBoost `interaction_constraints`), is monotone (`monotone_constraints`), and its total log-odds contribution after the leaf LR is centred and clipped to ±cap | bound is explicit and inside one calibrated model; contribution is additive, so it can be shown per file |
| C3 – scale the contribution | multiply the qualitative contribution by α | no hard bound |

`LeafLRModel(features, capped_feature="qual_logit", cap=0.25)` implements C2. Because interactions are forbidden, every tree either uses only the capped feature or never uses it; the leaf-LR coefficients of the first group sum to the feature's contribution, which is centred on the training mean and clipped.

## Result on synthetic data

| | Gini OOT | max score shift | lifted into APPROVE |
|---|---|---|---|
| unconstrained | 0.532 | 69 | 28% |
| **capped ±0.25** | 0.528 | 26 | 12% |
| capped ±0.5 | 0.533 | 46 | 24% |

A cap of ±0.25 log-odds means the questionnaire can multiply or divide the odds of default by at most e^0.25 ≈ 1.28.

## Complementary measures

* Remove the most self-assessed questions from the model and turn them into **rules** (worst grades → knockout, middle grade → tighten).
* Monitor **the share of files hitting the cap by branch / officer** – a rising share is an early sign of optimistic scoring.
