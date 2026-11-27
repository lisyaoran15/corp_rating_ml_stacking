# Demo results (synthetic data)

All numbers below come from randomly generated data and only illustrate the method.

## 1. Customer layer - one sub-model per data source

| sub-model | Gini dev (OOF) | Gini OOT | n features |
|---|---|---|---|
| Financial (IPW) | 0.569 | 0.523 | 8 |
| Qualitative | 0.475 | 0.535 | 8 |
| Qualitative + officer-rated repayment source | 0.477 | 0.548 | 9 |

The officer-rated repayment source gives the best grade to 88% of customers. It adds discrimination, but it is the answer most exposed to optimistic scoring, so the blueprint moves it out of the model into decision rules (grade >= 3: knockout candidate, grade 2: tighten).

## 2-3. Loan layer - stacking and bounded qualitative influence

Score shift = how many score points the loan score moves when only the qualitative sub-model goes from its 10% worst to its 10% best value.

| method | Gini OOF | Gini OOT | median shift | max shift | to APPROVE if best-rated |
|---|---|---|---|---|---|
| Average of sub-model logits | 0.431 | 0.418 |  |  |  |
| Loan characteristics only | 0.318 | 0.331 |  |  |  |
| Logistic-regression stacking |  | 0.542 |  |  |  |
| Leaf-LR stacking (qualitative unconstrained) | 0.552 | 0.532 | 45 | 69 | 28% |
| Leaf-LR stacking, qualitative capped +/-0.25 (CHOSEN) | 0.537 | 0.528 | 20 | 26 | 12% |
| Leaf-LR stacking, qualitative capped +/-0.5 | 0.546 | 0.533 | 38 | 46 | 24% |

Check: shrinking the qualitative input towards its median and retraining gives identical predictions - trees only see the order of values, so influence has to be bounded on the *contribution*, not on the input.

## 4. Rank score and three-zone scenario

Scenario 'cautious': bad rate in APPROVE <= 30% of the portfolio bad rate, <= 30% of good customers declined, smallest REFER zone. Thresholds anchored on integer scores: **APPROVE if score >= 61, DECLINE if score < 34** (identical to the underlying risk thresholds).

## 5. Hard (knockout) rules

Candidates are scanned; the decisive numbers are measured on the files a rule would actually change (not already DECLINE).

| rule | condition | n | bad_rate | wilson_low | bad_rate_OOF | bad_rate_OOT | already_declined | n_changed | bad_rate_changed | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| K1 | dpd_now >= 1 | 339 | 44.8% | 39.6% | 47.4% | 40.5% | 61.7% | 130 | 23.8% | KNOCKOUT |
| K2 | dpd_max_12m >= 30 | 960 | 30.4% | 27.6% | 30.8% | 29.8% | 59.4% | 390 | 14.6% | KNOCKOUT |
| K3 | bureau_max_group >= 3 | 83 | 42.2% | 32.1% | 47.1% | 34.4% | 67.5% | 27 | 22.2% | KNOCKOUT |
| K4 | bureau_max_group >= 2 | 681 | 23.8% | 20.7% | 24.6% | 22.5% | 56.7% | 295 | 9.5% | near (policy) |
| K5 | tax_enforcement_36m >= 1 | 494 | 32.0% | 28.0% | 33.8% | 28.3% | 59.3% | 201 | 14.4% | KNOCKOUT |
| K6 | tax_debt_36m >= 1 | 2049 | 16.4% | 14.9% | 16.2% | 17.0% | 46.9% | 1089 | 7.2% | monitor |
| K7 | officer_repayment_q >= 3 | 486 | 21.8% | 18.4% | 20.6% | 24.1% | 48.6% | 250 | 10.8% | monitor |
| K8 | related_group_bad >= 1 | 271 | 22.5% | 17.9% | 22.4% | 22.6% | 57.6% | 115 | 6.1% | near (policy) |

Adopted knockouts: K1, K2, K3, K5; tighten rule T1 (officer grade 2: APPROVE -> REFER).

| layer | sample | APPROVE | bad rate APPROVE | DECLINE | bad rate DECLINE | defaults let through |
|---|---|---|---|---|---|---|
| score only | OOF | 39.0% | 3.3% | 34.0% | 22.6% | 11.6% |
| score only | OOT | 39.5% | 3.4% | 33.4% | 21.3% | 12.7% |
| + hard rules | OOF | 37.4% | 3.1% | 37.1% | 21.9% | 10.4% |
| + hard rules | OOT | 37.2% | 3.1% | 37.8% | 20.4% | 10.8% |
| + hard rules + tighten | OOF | 34.6% | 3.1% | 37.1% | 21.9% | 9.8% |
| + hard rules + tighten | OOT | 34.0% | 3.2% | 37.8% | 20.4% | 10.4% |

## 6. Segment fairness

Flagged = relative O/E outside [0.8, 1.2] with p < 0.05 in BOTH samples.

| dimension | group | n | bad_rate | rel_OE_OOF | rel_OE_OOT | approve_rate | bad_rate_in_approve | good_declined | flag |
|---|---|---|---|---|---|---|---|---|---|
| sector | agriculture | 1426 | 11.6% | 1.092 | 0.895 | 34.2% | 2.9% | 33.6% | False |
| sector | construction | 2486 | 13.3% | 1.029 | 1.154 | 28.4% | 3.3% | 39.6% | False |
| sector | manufacturing | 4019 | 10.1% | 1.001 | 0.996 | 36.9% | 2.9% | 29.9% | False |
| sector | services | 2845 | 8.3% | 0.829 | 0.806 | 35.7% | 2.3% | 30.3% | False |
| sector | trade | 6069 | 11.1% | 1.013 | 1.051 | 34.8% | 3.6% | 33.1% | False |
| sector | transport | 1225 | 11.4% | 1.135 | 0.932 | 34.2% | 3.8% | 33.6% | False |
| segment | large | 1566 | 11.1% | 0.844 | 0.938 | 27.8% | 3.0% | 39.2% | False |
| segment | medium | 5798 | 12.6% | 1.019 | 1.146 | 32.0% | 3.4% | 35.3% | False |
| segment | small | 10706 | 9.8% | 1.017 | 0.916 | 36.7% | 3.1% | 30.7% | False |
| product | LT_TERM | 1447 | 5.7% | 0.875 | 0.864 | 57.7% | 3.2% | 16.0% | False |
| product | MT_TERM | 3098 | 6.6% | 0.968 | 0.829 | 55.8% | 3.2% | 18.2% | False |
| product | OVERDRAFT | 2270 | 5.8% | 0.952 | 0.837 | 61.5% | 2.4% | 15.5% | False |
| product | ST_ONE_OFF | 5402 | 17.2% | 1.029 | 1.094 | 8.8% | 2.9% | 59.6% | False |
| product | ST_REVOLVING | 5853 | 10.4% | 0.998 | 0.993 | 30.5% | 3.7% | 29.7% | False |
| new_customer | existing | 12577 | 10.9% | 1.009 | 0.998 | 33.9% | 3.2% | 33.2% | False |
| new_customer | new | 5493 | 10.5% | 0.979 | 1.006 | 35.7% | 3.1% | 32.2% | False |

## 7. Refresh frequency

Loan-layer Gini OOT with sub-model inputs from the latest year: **0.528**; with inputs one year older: **0.456**. Each data source has its own natural refresh cycle (annual statements, per-review questionnaire, monthly bureau, daily behaviour); keeping one sub-model per source lets each be re-scored and retrained on its own cadence, with a staleness rule (e.g. treat a sub-score older than 24 months as missing).

## Figures

![combination](combination_methods.png)

![bounded influence](bounded_influence.png)

![scores](score_distribution.png)
