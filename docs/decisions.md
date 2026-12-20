# Responsible AI decision records

## Decision 1 — Use supportive cancellation interventions

- **Context:** The cancellation model has low prevalence and imperfect precision.
- **Decision:** Use the score only for confirmation and human-support
  prioritization; never automatically deny an order.
- **Consequence:** False alarms create contact burden, but customers retain
  service access and a human escalation path.

## Decision 2 — Use the saved 0.10 threshold

- **Context:** Part B Stage 2 selected 0.10 using training out-of-fold cost
  (`INR 120` per FN and `INR 15` per FP).
- **Decision:** Reuse the saved threshold without retuning on the test set.
- **Consequence:** The decision is reproducible and avoids test leakage, while
  the cost assumptions must be revisited if operations change.

## Decision 3 — Do not place identifiers in prediction logs

- **Context:** Request identifiers and raw fields can link operational records
  or reveal personal information.
- **Decision:** Log only timestamp, model version, endpoint, prediction,
  confidence and latency; do not pseudonymise and retain identifiers.
- **Consequence:** Debugging cannot directly trace a log line to an order, so
  controlled application-level correlation must be designed separately if
  needed.

## Risk register

| Risk | Likelihood/impact | Control |
|---|---|---|
| False cancellation alerts | High / medium | Supportive wording, human review, monitor precision |
| City-level disparity | Medium / high | Fairness metrics by city and investigate selection-ratio flags |
| Drift or stale behaviour | Medium / high | KS/PSI monitoring and retraining rule from Task 5 |
| Privacy leakage | Medium / high | Omit identifiers and raw request bodies from logs |
| ETA overconfidence | Medium / medium | Present as an estimate; do not use for punitive decisions |
