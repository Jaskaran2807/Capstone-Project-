# Part E verification log

## Task 1 API checks

Command:

```text
PYTHONPATH=. .venv/Scripts/python.exe tests/api_checks.py
```

Output:

```text
valid endpoints: passed
invalid items=0 returns 422: passed
five-row offline/API parity: passed
parity outputs: [(67.39174009137878, 0.07659771772593305), (57.849627202643106, 0.01724895387071475), (50.7592168779614, 0.024108583203375333), (43.54528522196716, 0.024338499417855042), (63.54838801728316, 0.0811768125542948)]
support injection refused: passed
model threshold: 0.1
```

The five ETA and cancellation values were independently calculated directly
from the saved pipelines and matched API results within `1e-9`.

### Limitation

The repository did not contain separate Part D `guardrails/input_guard.py` and
`guardrails/output_guard.py` modules. The API therefore implements a tested
API-local keyword injection check, dense-threshold refusal, and basic email,
phone, card and non-allow-listed-link masking. It does not claim a separate
model-based security classifier or a full Part D guardrail module.

## Task 2 packaging checks

Docker was unavailable on the verification machine:

```text
docker: unavailable
```

The intended commands are:

```text
docker build -t masai-capstone .
docker run --rm -p 8000:8000 masai-capstone
curl http://localhost:8000/health
```

No successful Docker build, container startup or `/health` response is claimed.
Static checks confirmed the slim base, dependency-first copy order, CPU PyTorch
index, Uvicorn command, and required port/host. The Chroma store is excluded
from the build context; when it or its model is unavailable, `/support/ask`
returns the exact refusal with `refused: true`.

## Task 3 release-gate checks

Passing command:

```text
PYTHONPATH=. .venv/Scripts/python.exe mlops/pipeline_gates.py
```

Actual result:

```text
data_quality_gate: PASS
model_gate: PASS
output_gate: PASS
overall: PASS
passing_exit_code=0
```

Measured ETA RMSE was `5.967371247634` versus baseline
`14.475624072435` and required maximum `10.132936850704`. Cancellation PR-AUC
was `0.209433016862` versus required `0.131270903010`; engineered feature count
was `19`, transformed feature count was `33`, and training minority share was
`0.065426421405`.

Deliberately failing command:

```text
PYTHONPATH=. .venv/Scripts/python.exe mlops/pipeline_gates.py --demo-failure
```

The temporary copy with constant `items` produced:

```text
data_quality_gate: FAIL
reasons: ["no_constant_feature"]
overall: FAIL
demo_failure_exit_code=1
```

The source `data/train.csv` was not modified.

## Task 4 monitoring checks

Command:

```text
PYTHONPATH=. .venv/Scripts/python.exe tests/monitoring_checks.py
```

The test client sent 200 prediction requests: 100 ETA and 100 cancellation
requests. Actual monitoring snapshot:

```text
total_predictions=200
total_errors=0
cancel_flag_share_last_100=0.0
latency_count=200
p50_ms=19.74810002138838
p95_ms=34.082134993514046
p99_ms=82.0707029511685
log_lines=200
privacy-safe keys: passed
```

P99 matters more than the average for user-facing reliability because it shows
the slow tail experienced by the slowest approximately one percent of
requests.

Twenty sample JSONL records:

```json
{"confidence": 1.0, "endpoint": "/predict/eta", "latency_ms": 81.91019995138049, "model_version": "eta_pipeline.joblib", "prediction": 67.39174009137878, "timestamp": "2026-12-20T12:01:59.375608+00:00"}
{"confidence": 1.0, "endpoint": "/predict/eta", "latency_ms": 18.172699958086014, "model_version": "eta_pipeline.joblib", "prediction": 67.39174009137878, "timestamp": "2026-12-20T12:01:59.399001+00:00"}
{"confidence": 1.0, "endpoint": "/predict/eta", "latency_ms": 19.227499957196414, "model_version": "eta_pipeline.joblib", "prediction": 67.39174009137878, "timestamp": "2026-12-20T12:01:59.422705+00:00"}
{"confidence": 1.0, "endpoint": "/predict/eta", "latency_ms": 19.04919999651611, "model_version": "eta_pipeline.joblib", "prediction": 67.39174009137878, "timestamp": "2026-12-20T12:01:59.446860+00:00"}
{"confidence": 1.0, "endpoint": "/predict/eta", "latency_ms": 20.729899988509715, "model_version": "eta_pipeline.joblib", "prediction": 67.39174009137878, "timestamp": "2026-12-20T12:01:59.471704+00:00"}
{"confidence": 1.0, "endpoint": "/predict/eta", "latency_ms": 23.01540004555136, "model_version": "eta_pipeline.joblib", "prediction": 67.39174009137878, "timestamp": "2026-12-20T12:01:59.498929+00:00"}
{"confidence": 1.0, "endpoint": "/predict/eta", "latency_ms": 19.030799972824752, "model_version": "eta_pipeline.joblib", "prediction": 67.39174009137878, "timestamp": "2026-12-20T12:01:59.521547+00:00"}
{"confidence": 1.0, "endpoint": "/predict/eta", "latency_ms": 18.025900004431605, "model_version": "eta_pipeline.joblib", "prediction": 67.39174009137878, "timestamp": "2026-12-20T12:01:59.543404+00:00"}
{"confidence": 1.0, "endpoint": "/predict/eta", "latency_ms": 16.975699923932552, "model_version": "eta_pipeline.joblib", "prediction": 67.39174009137878, "timestamp": "2026-12-20T12:01:59.564200+00:00"}
{"confidence": 1.0, "endpoint": "/predict/eta", "latency_ms": 16.807799926027656, "model_version": "eta_pipeline.joblib", "prediction": 67.39174009137878, "timestamp": "2026-12-20T12:01:59.584629+00:00"}
{"confidence": 1.0, "endpoint": "/predict/eta", "latency_ms": 17.184600001201034, "model_version": "eta_pipeline.joblib", "prediction": 67.39174009137878, "timestamp": "2026-12-20T12:01:59.606416+00:00"}
{"confidence": 1.0, "endpoint": "/predict/eta", "latency_ms": 16.85200002975762, "model_version": "eta_pipeline.joblib", "prediction": 67.39174009137878, "timestamp": "2026-12-20T12:01:59.627152+00:00"}
{"confidence": 1.0, "endpoint": "/predict/eta", "latency_ms": 16.67239994276315, "model_version": "eta_pipeline.joblib", "prediction": 67.39174009137878, "timestamp": "2026-12-20T12:01:59.647464+00:00"}
{"confidence": 1.0, "endpoint": "/predict/eta", "latency_ms": 18.187299952842295, "model_version": "eta_pipeline.joblib", "prediction": 67.39174009137878, "timestamp": "2026-12-20T12:01:59.669730+00:00"}
{"confidence": 1.0, "endpoint": "/predict/eta", "latency_ms": 21.474999957717955, "model_version": "eta_pipeline.joblib", "prediction": 67.39174009137878, "timestamp": "2026-12-20T12:01:59.695706+00:00"}
{"confidence": 1.0, "endpoint": "/predict/eta", "latency_ms": 17.388999927788973, "model_version": "eta_pipeline.joblib", "prediction": 67.39174009137878, "timestamp": "2026-12-20T12:01:59.717137+00:00"}
{"confidence": 1.0, "endpoint": "/predict/eta", "latency_ms": 26.998799992725253, "model_version": "eta_pipeline.joblib", "prediction": 67.39174009137878, "timestamp": "2026-12-20T12:01:59.749148+00:00"}
{"confidence": 1.0, "endpoint": "/predict/eta", "latency_ms": 19.07579996623099, "model_version": "eta_pipeline.joblib", "prediction": 67.39174009137878, "timestamp": "2026-12-20T12:01:59.773414+00:00"}
{"confidence": 1.0, "endpoint": "/predict/eta", "latency_ms": 18.418199964798987, "model_version": "eta_pipeline.joblib", "prediction": 67.39174009137878, "timestamp": "2026-12-20T12:01:59.796579+00:00"}
{"confidence": 1.0, "endpoint": "/predict/eta", "latency_ms": 28.972000000067055, "model_version": "eta_pipeline.joblib", "prediction": 67.39174009137878, "timestamp": "2026-12-20T12:01:59.830337+00:00"}
```

## Task 5 drift checks

Command:

```text
PYTHONPATH=. .venv/Scripts/python.exe tests/drift_checks.py
```

Actual result:

```text
reference: data/train.csv
comparisons: data/test.csv, seeded shifted test (seed=42)
shifted heavy_rain rows: 598
numeric KS and PSI checks: passed
weather categorical PSI and missing category: passed
excluded model inputs marked: passed
```

The shifted data increased every distance by 4 and relabelled 396 rows to
heavy rain because this repository's test file contains 202 original heavy-rain
rows; the final count is exactly 598 of 2,392. This is simulated drift, not a
claim about production traffic. The detector reports actual bin counts after
duplicate quantile edges are removed and treats missing weather as its own
category.

## Task 6 Responsible AI checks

Command:

```text
PYTHONPATH=. .venv/Scripts/python.exe tests/responsible_ai_checks.py
```

Actual result:

```text
fairness cities: 5
selection ratio: 0.7927479844370463
selection ratio flagged: True
privacy inventory entries: 41
oversight bands: 3, orders per 1000 sum: 1000
model metrics and Responsible AI checks: passed
```

The fairness metrics were computed at threshold `0.10`: demographic parity
difference `0.04039338008239718` and equal-opportunity difference
`0.15375000000000005`. Overall ETA RMSE/MAE were `5.967371247633738` and
`4.6104409997914235`; cancellation precision, recall, F1 and PR-AUC were
`0.18181818181818182`, `0.4968152866242038`, `0.26621160409556316` and
`0.20943301686232926`.

The executable inventory covered 41 columns/keys across the six CSV files and
the three JSON files present in `data/`. All were marked `do not log`.
The oversight bands scaled to 1,000 orders were `820.652`, `178.094` and
`1.254` orders respectively. These are held-out test-set analyses, not
production fairness or privacy measurements.

## Task 7 README and version-control checks

`README.md` was updated with the project layout, free-path choices, ordered
reproduction commands and one-line expected results, and API startup
instructions.

The exact Task 7 history requirement could not be verified or created:

```text
git: unavailable
workspace: not a Git repository
```

Accordingly, no 12-commit, eight-day `main` history or public repository URL is
claimed. The implementation remains modular and the limitation is documented
in `README.md`.

Drift result tables (KS is not applicable to categorical weather):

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
