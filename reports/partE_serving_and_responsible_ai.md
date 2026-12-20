<!-- PARTE_TASK1_START -->
## Part E Task 1: API

The FastAPI application is implemented in `app/main.py`. It provides the required root, health, info, ETA, cancellation-risk and support endpoints. The saved ETA and cancellation pipelines are loaded once during application startup from `models/`; both retain `src.features.build_features` as their first pipeline step and their training-derived restaurant-frequency dictionaries.

Request bodies use Pydantic validation. `items` must be at least 1, `weather` is restricted to `clear`, `rain` and `heavy_rain`, and unknown fields are rejected.

The support endpoint applies an input-injection check, the existing Task 4 retrieval and dense threshold guardrail, and output masking/removal for basic personal data and non-allow-listed links. The Part D deterministic grounded assistant is loaded lazily only when a non-blocked support question requires retrieval.

Because separate Part D `guardrails/input_guard.py` and `guardrails/output_guard.py`
modules were not present, these checks are implemented locally in `app/main.py`.
The API does not claim a model-based security classifier or a complete standalone
guardrail module.

### Verification

The plain-Python checks are in `tests/api_checks.py`. They use `TestClient` inside its context manager so application startup loads the models. The checks cover all valid endpoints, invalid `items=0` validation, five clean `data/test.csv` rows with ETA and cancel probabilities matching direct offline pipeline calls within `1e-9`, and refusal of a prompt-injection attempt.

<!-- PARTE_TASK1_END -->
<!-- PARTE_TASK2_START -->
## Part E Task 2: packaging and Docker

`requirements.txt` pins the imported runtime dependencies and includes the
PyTorch CPU wheel index. `Dockerfile` uses `python:3.12-slim`, copies and
installs requirements before application code for layer caching, copies the
saved models and required runtime data, and starts Uvicorn on port 8000 with
host `0.0.0.0`. `.dockerignore` excludes virtual environments, caches, logs,
tests, reports, development data and the gitignored `chroma_store/`.

Docker was unavailable on the verification machine, so no Docker build, run or
container `/health` response is claimed. Static configuration checks passed.
When the Chroma store or model is absent in a container, `/support/ask` returns
the exact Task 4 refusal with `refused: true`, as permitted by the assignment.

<!-- PARTE_TASK2_END -->
<!-- PARTE_TASK3_START -->
## Part E Task 3: release gates

`mlops/pipeline_gates.py` implements data-quality, model-quality and output
gates. Each returns a pass/fail value with reasons and metrics; the executable
exits non-zero whenever any gate fails.

The data-quality gate checks the saved pipeline's imputation output, the exact
19 engineered feature columns, binary `cancelled`, non-constant features and a
minimum minority-class share of 5%. The model gate checks ETA test RMSE against
the 30%-below-baseline requirement, cancellation PR-AUC against twice the test
positive rate, and finite probabilities. The output gate checks binary
cancel-risk labels and strictly positive ETA predictions.

### Passing run

The normal run passed all three gates:

```text
data_quality_gate: PASS
model_gate: PASS
output_gate: PASS
overall: PASS
```

Measured model metrics were ETA RMSE `5.967371247634` versus baseline
`14.475624072435` and required maximum `10.132936850704`; cancellation PR-AUC
was `0.209433016862` versus required `0.131270903010`. The training minority
share was `0.065426421405`, and the engineered feature count was `19`.

### Deliberately failing run

`--demo-failure` creates a temporary copy of `data/train.csv` with `items`
constant, without modifying the source dataset. It failed as intended:

```text
data_quality_gate: FAIL
reasons: ["no_constant_feature"]
overall: FAIL
```

The 5% minority-share threshold is configurable because naturally rare events
may require a lower operational threshold, but relaxing it trades away class
balance assurance and should be justified with domain evidence.

<!-- PARTE_TASK3_END -->
<!-- PARTE_TASK4_START -->
## Part E Task 4: structured logging and monitoring

`mlops/monitoring.py` maintains a total-predictions counter, total-errors
counter, a gauge for the share of flagged cancellation predictions in the last
100 cancellation requests, and a latency distribution. The ETA and
cancel-risk API endpoints write privacy-safe JSON lines to
`logs/predictions.jsonl` with timestamp, model version, endpoint, prediction,
confidence and latency in milliseconds. Raw request bodies, personal data and
keys are not logged.

The executable check sent 200 requests through `TestClient`—100 ETA and 100
cancel-risk requests—and verified exactly 200 log records and all metric
updates. The observed P50, P95 and P99 latencies were respectively
`19.74810002138838`, `34.082134993514046` and `82.0707029511685` ms. P99 is
more operationally important than the average for user-facing reliability
because it exposes the slow tail experienced by roughly the slowest one percent
of requests.

The ETA pipeline does not expose a calibrated uncertainty estimate, so its
required numeric confidence field is recorded as the explicit value `1.0`;
this must not be interpreted as statistical confidence.

Twenty sample records and the complete run output are in
`docs/verification_log.md`. This is reproducible local in-process monitoring,
not a production metrics backend or distributed observability deployment.

<!-- PARTE_TASK4_END -->
<!-- PARTE_TASK5_START -->
## Part E Task 5: data drift detection

`mlops/drift.py` compares `data/train.csv` with `data/test.csv` and a
deterministic simulated production copy. It computes two-sample KS statistics
and quantile-bin PSI for `items`, `order_value_inr`, `distance_km`,
`prep_time_min`, `rider_load` and `promo_used`, ignoring missing numeric values.
Duplicate quantile edges are removed and the actual bin count is reported.
`promo_used` correctly collapses to one bin with PSI zero. `weather` uses
categorical PSI over `clear`, `rain`, `heavy_rain` and an explicit missing
category.

The shifted copy uses seed 42, increases every `distance_km` by 4, and
relabels randomly selected non-heavy-rain weather rows until heavy rain is
exactly 598 of 2,392 rows (25%). `prep_time_min` and `rider_load` are reported
as monitored inputs but marked `not a model feature`, consistent with the
leakage register.

PSI is classified as no drift below 0.1, monitor from 0.1 through 0.2, and
significant drift above 0.2. The local check passed all KS/PSI schema,
bin-count, missing-weather and simulated-shift assertions. These results
represent a reproducible simulated shift, not observed production drift.

Summary tables from the executed detector:

| Comparison | Feature | KS statistic | PSI | Bins | Status |
|---|---|---:|---:|---:|---|
| test | items | 0.013796 | 0.001664 | 6 | no drift |
| test | order_value_inr | 0.027174 | 0.003610 | 10 | no drift |
| test | distance_km | 0.021568 | 0.006631 | 10 | no drift |
| test | prep_time_min | 0.013892 | 0.004936 | 10 | no drift |
| test | rider_load | 0.012591 | 0.003030 | 5 | no drift |
| test | promo_used | 0.014423 | 0.000000 | 1 | no drift |
| test | weather | n/a | 0.004087 | 4 | no drift |
| shifted test | items | 0.013796 | 0.001664 | 6 | no drift |
| shifted test | order_value_inr | 0.027174 | 0.003610 | 10 | no drift |
| shifted test | distance_km | 0.627199 | 4.923229 | 10 | significant drift |
| shifted test | prep_time_min | 0.013892 | 0.004936 | 10 | no drift |
| shifted test | rider_load | 0.012591 | 0.003030 | 5 | no drift |
| shifted test | promo_used | 0.014423 | 0.000000 | 1 | no drift |
| shifted test | weather | n/a | 0.241776 | 4 | significant drift |

The retraining rule is: investigate any significant drift and confirm it with
data quality and outcome-performance checks before retraining. Retrain only
after the drift is persistent or performance has degraded, then validate the
candidate against the untouched reference evaluation procedure before release.

<!-- PARTE_TASK5_END -->
<!-- PARTE_TASK6_START -->
## Part E Task 6: Responsible AI

### Fairness

Fairness was calculated on `data/test.csv` at the saved cancellation threshold
of `0.10`, using `cancelled=1` as the positive class.

| City | N | Positives | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Bengaluru | 445 | 30 | 0.193258 | 0.500000 | 0.171084 | 0.174419 |
| Delhi | 466 | 22 | 0.154506 | 0.500000 | 0.137387 | 0.152778 |
| Hyderabad | 449 | 25 | 0.167038 | 0.560000 | 0.143868 | 0.186667 |
| Mumbai | 549 | 48 | 0.194900 | 0.520833 | 0.163673 | 0.233645 |
| Pune | 483 | 32 | 0.184265 | 0.406250 | 0.168514 | 0.146067 |

The demographic parity difference is `0.040393`; the equal-opportunity
difference is `0.153750`; and the selection ratio is `0.792748`, which is
flagged because it is below `0.80`. Each city has only 22–48 positives, so the
TPR comparison is statistically fragile and is not evidence that city causes
the outcome. A mitigation is to calibrate or constrain thresholds using a
training-only fairness validation procedure; the trade-off is that separate
thresholds reduce operational simplicity and can lower overall cost or
comparability.

### Privacy

The complete column/key inventory for all six CSV files and the three JSON
files present in this repository is in `docs/privacy_inventory.md`. Prediction
logs should store identifiers **not at all**, rather than pseudonymised: the
Task 4 schema already excludes raw request fields and identifiers. Pseudonymisation
replaces an identifier with a consistently protected token that can still be
re-linked under control; anonymisation irreversibly removes that link.

### Model documentation

`docs/model_card_eta.md` and `docs/model_card_cancel_risk.md` document intended
use, training data, overall and city-segment metrics, limitations and ethical
considerations. `docs/decisions.md` contains three decision records and a risk
register.

### Human oversight policy

The bands use the saved `0.10` threshold and the Part B cost-sweep `0.50`
reference boundary. Counts are observed test-set rates scaled to 1,000 orders.
Cost columns show the established INR 120 false-negative and INR 15
false-positive cost contribution; staffing cost was not supplied and is not
invented.

| Risk band | Action | Orders / 1,000 | FN cost / 1,000 | FP cost / 1,000 |
|---|---|---:|---:|---:|
| `<0.10` | No action | 820.652 | 3963.211 | 0.000 |
| `0.10–<0.50` | Proactive confirmation message | 178.094 | 0.000 | 2201.087 |
| `>=0.50` | Human support call | 1.254 | 0.000 | 0.000 |

This policy is advisory: no band automatically denies service, and customers
must retain a human escalation route. All results are local test-set analyses,
not evidence of production fairness or production privacy risk.

<!-- PARTE_TASK6_END -->
<!-- PARTE_TASK7_START -->
## Part E Task 7: version control and README

`README.md` now explains the project, repository layout, free-path choices,
exact reproduction commands in order with their expected one-line results, and
how a new engineer runs the API. The project remains modular, with shared code
in `src/`, API code in `app/`, and MLOps checks in `mlops/`.

The assignment also requires at least 12 meaningful commits on `main` across
at least eight calendar days between 1 and 20 December 2026, with experiments
kept out of `main` until merged. This workspace has no `.git` repository and
the `git` executable is unavailable, so that history cannot be created or
verified here. No commit history or public repository URL is claimed. The
README records this limitation honestly; all locally executable reproduction
commands and prior-task checks remain available.

<!-- PARTE_TASK7_END -->
