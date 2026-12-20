# Model card: cancellation-risk pipeline

## Intended use

Estimate the probability that an order will be cancelled so operations can
prioritize a supportive confirmation or human follow-up. It is not a judgment
of customer character, creditworthiness or entitlement to service.

## Training data and method

The saved pipeline was trained on `data/train.csv` with the canonical
`src.features.build_features` transformation. The decision threshold `0.10`
was selected from training out-of-fold business cost and stored in
`models/cancel_threshold.json`. The held-out test set below is reporting-only.

## Metrics

At threshold 0.10, overall test precision is **0.181818**, recall is
**0.496815**, F1 is **0.266212**, and PR-AUC is **0.209433**.

| City | N | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Bengaluru | 445 | 0.174419 | 0.500000 | 0.258621 |
| Delhi | 466 | 0.152778 | 0.500000 | 0.234043 |
| Hyderabad | 449 | 0.186667 | 0.560000 | 0.280000 |
| Mumbai | 549 | 0.233645 | 0.520833 | 0.322581 |
| Pune | 483 | 0.146067 | 0.406250 | 0.214876 |

## Limitations and ethical considerations

Cancellation is rare, so precision is low and many flagged orders are false
alarms. Probabilities and threshold decisions must not be used to deny service
or apply punitive treatment. City-level positive counts are small (22–48 in
this test), so fairness comparisons have high uncertainty and require ongoing
monitoring. Human support must be available for an affected customer.
