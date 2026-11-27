# 07 · Fairness when the applicants are companies

There is no gender or age of a company. Fairness here means the model is **not systematically wrong for an identifiable group** of customers or loans, and that decisions follow real risk.

## Two views (`fairness_table`)

1. **Calibration fairness.** For each group, relative O/E = (observed defaults / expected defaults in the group) ÷ (overall O/E), with a z-test. A group is flagged only if relative O/E is outside [0.8, 1.2] **and** significant (p < 0.05) **in both** the development and the out-of-time sample – one sample alone produces too many false alarms.
2. **Decision fairness.** Approval rate, bad rate inside APPROVE, and share of good customers declined, per group.

Different approval rates are not unfair by themselves – short-term one-off loans *are* riskier than overdrafts. What matters is that the bad rate inside APPROVE stays low for every group and that no group is consistently over- or under-predicted.

## Groups worth checking

Company size segment, sector, product, loan size quartile, new vs existing customer, **and data-availability groups** (has full statements / only ratios / no financial score). The last one is easy to forget and often the most revealing.

## Reading the flags

A flag is a question, not a verdict. Typical explanations met in practice:

* **Selection effects in history**: statements were stored mostly when risky customers were re-reviewed, so "has statements" looks under-predicted. This changes once every new application carries statements – verify during a parallel run.
* **Genuine segment risk** not captured by inputs (e.g. one sector) – monitor quarterly, then recalibrate by segment or add a tighten rule if it persists.
* Over-prediction for large companies – the model is conservative there; acceptable, but costs business.

Never adjust scores by hand for a group; fix data, recalibrate, or add an explicit, documented rule.
