# MASAI Capstone Project

This repository contains the MASAI food-delivery ETA, cancellation-risk,
support-assistant and MLOps implementation from Parts A–E. The API serves the
two saved Part B pipelines and the grounded support workflow.

## Repository layout

```text
app/          FastAPI application and support assistant
data/         Generated CSV/JSON data
docs/         Verification log, model cards, decisions and inventories
models/       Saved ETA/cancellation pipelines and threshold
mlops/        Release gates, monitoring, drift and Responsible AI modules
prompts/      Assistant prompts
reports/      Part A–E reports
scripts/      Part A–D reproducible task scripts
src/          Feature engineering and shared project modules
tests/        Executable API, monitoring, drift and Responsible AI checks
Dockerfile    Container packaging for the API
```

## Free-path choices

- Part D Task 1 uses the assignment-permitted deterministic local triage stub;
  no paid or account-gated API is used.
- Part D Task 3 uses the free
  `cross-encoder/ms-marco-MiniLM-L-6-v2` model locally on CPU.
- Part D Task 4 uses the assignment-permitted deterministic grounded answer
  stub because a local instruction-tuned generator was not feasible.
- Docker configuration uses a CPU PyTorch wheel index. Docker was unavailable
  on the verification machine, so no container build or runtime result is
  claimed.

## Exact reproduction commands

Run these commands from the repository root. On Windows PowerShell, the
environment used for the recorded run was `.venv/Scripts/python.exe`; on a
standard environment replace that path with `python`.

```text
PYTHONPATH=. .venv/Scripts/python.exe tests/api_checks.py
```

One-line result: `valid endpoints: passed` / `five-row offline/API parity: passed`
and the command exits `0`.

```text
PYTHONPATH=. .venv/Scripts/python.exe mlops/pipeline_gates.py
```

One-line result: `overall: PASS` and the command exits `0`.

```text
PYTHONPATH=. .venv/Scripts/python.exe mlops/pipeline_gates.py --demo-failure
```

One-line result: `overall: FAIL` with reason `no_constant_feature`; the
deliberate demonstration exits `1`.

```text
PYTHONPATH=. .venv/Scripts/python.exe tests/monitoring_checks.py
```

One-line result: `simulated requests: 200` and `privacy-safe keys: passed`.

```text
PYTHONPATH=. .venv/Scripts/python.exe tests/drift_checks.py
```

One-line result: `numeric KS and PSI checks: passed`.

```text
PYTHONPATH=. .venv/Scripts/python.exe tests/responsible_ai_checks.py
```

One-line result: `model metrics and Responsible AI checks: passed`.

The exact recorded outputs, metrics, sample logs and limitations are in
`docs/verification_log.md`.

## Running the API

Install the pinned dependencies, then run from the repository root:

```text
PYTHONPATH=. .venv/Scripts/python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/health`. The container equivalent is:

```text
docker build -t masai-capstone .
docker run --rm -p 8000:8000 masai-capstone
```

The Docker commands were not executable on the verification machine because
Docker was unavailable.

## Version-control status

Task 7 requires at least 12 meaningful commits on `main` across at least eight
calendar days between 1 and 20 December 2026, with experiments kept out of
`main` until merged. This workspace has no `.git` repository and the `git`
executable is unavailable, so that history cannot be created or independently
verified here. No commit history or public GitHub `main` URL is fabricated.
The code is organized into modules rather than one monolithic script, and the
README/reproduction portion of Task 7 is complete.
