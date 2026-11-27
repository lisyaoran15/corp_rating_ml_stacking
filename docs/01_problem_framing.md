# 01 · Framing the problem in two layers

## Two questions, not one

An corporate loan decision mixes two questions:

1. **How risky is this company?** – answered from what we know about the customer (statements, questionnaire, bureau, behaviour).
2. **How risky is this company *with this loan*?** – the same company is a different risk for a small revolving overdraft than for a large one-off construction loan.

Treating them separately gives a **customer layer** (one sub-model per data source) and a **loan layer** (combines customer-layer risk with loan characteristics). The loan layer is what drives the decision.

## Labels per layer

Both layers use the same *default event*: at any month-end in the observation window, the customer is in a non-performing grade **or** more than 90 days past due. Two details matter:

* **Default is a customer-level event.** All loans of a customer share the label.
* **Exclude customers already in default** at the reference date – they are not "predictable" and would inflate performance.

The windows differ:

| Layer | Unit | Window | Why |
|---|---|---|---|
| Customer | customer × credit-review | 12 month-ends from the review month | the review date is known |
| Loan | loan granted in year Y | month-ends from Jan Y to Dec Y+1 | when the loan system only keeps the grant *year*, extending the window guarantees ≥ 12 months after every grant date |

Consequences worth writing down: the loan-layer horizon is uneven (≈12–24 months), its base default rate is higher, and **the two layers' risk levels are not directly comparable** – which is one reason to show users a rank score per model rather than raw probabilities (see [04](04_calibration_and_scores.md)). If approval or first-disbursement dates are available, align the loan label to "12 months from grant".

## Point in time

Every input of a loan granted in year Y is taken **as of 31 Dec Y−1**: the last statement filed, the last questionnaire approved (and not older than a staleness limit), bureau and behaviour at that date. Sub-model scores fed to the loan layer are **out-of-fold** for customers that were in the sub-model's training sample.

## Sample design

* Development on early years with **grouped cross-validation by customer** (a customer never sits in two folds).
* **Out-of-time** test on a later year; a second out-of-time year can be used for ranking only when its outcome window is not yet complete.
* Watch for **regulatory changes in the label source** (e.g. a period when delinquency grades are frozen by regulation): check that a delinquency-only label gives the same conclusions.
