# 05 · Hard (knockout) rules as part of the system

Some facts should end the discussion: the customer is currently past due with us, is non-performing at another lender, is under tax enforcement. A model will usually score these files badly anyway, but "usually" is not good enough for policy, and the training sample often *excludes* customers already in default – so the model has never learned them.

## Two sources of rules

* **Policy** – current default status at the bank or elsewhere. Applied regardless of data, because those customers are outside the model's population.
* **Data** – scan every candidate signal (bureau, behaviour, tax, related parties, questionnaire answers, and even model features) for conditions that behave like "touch it and you default".

## How candidates are judged (`scan_knockouts`)

A knockout only changes the outcome of files that are **not already declined** by the score. So besides the overall bad rate, measure the bad rate *on the files it would change*.

| Criterion (level A – knockout) | Threshold |
|---|---|
| Sample size | n ≥ 30 |
| Bad rate when hit | ≥ 25% (≈ 5× portfolio average, > 2× the DECLINE zone) |
| Confidence | Wilson 95% lower bound ≥ bad rate of the DECLINE zone |
| Stability | development and out-of-time (when n ≥ 10) both ≥ DECLINE-zone bad rate |
| Customer-level check | ≥ 4× the customer-level average |

Level B ("near") = bad rate ≥ DECLINE zone with lower bound ≥ REFER zone – adopt only if policy wants it. Use natural, explainable thresholds (1 / 10 / 30 / 90 days) rather than optimised cut-offs.

## Operating rules

* **Order**: scope → hard rules → score zones → tighten → relax. A hard-rule hit is final; relax rules never apply to it.
* **Missing data never triggers a rule** – it produces a warning ("rule HRx not checkable"), so an empty field cannot silently pass or fail a file.
* **Keep the signal in the model too** if it still adds discrimination below the knockout level (e.g. tax events): the rule handles the severe cases, the model the gradient.
* **Measure the impact** layer by layer (score only → + hard rules → + tighten): share approved, bad rate in APPROVE, defaults let through.
* Validate the **data pipeline** of every rule field – e.g. a questionnaire answer stored as a bare number that the ETL never parsed will make a rule silently measure "no information".

## Back-testing

Re-score the loans granted to customers who are **in default today**, using the information available at grant time, and count how many would have been approved. Split by time-to-default: defaults more than 24 months after grant are outside the model's horizon and should be read separately.
