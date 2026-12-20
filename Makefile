# Retail forecasting lakehouse - local, no cloud required.
# Requires: Python 3.10/3.11, Java 17 or 21 (JDK) on PATH.
PYTHON  ?= python3.11
VENV    ?= .venv
PY      := $(VENV)/bin/python
PROFILE ?= demo
CLI     := $(PY) -m src.cli
export RETAIL_PROFILE := $(PROFILE)

.PHONY: help setup lock generate-data ingest transform train predict monitor test test-fast lint sql reproduce mlflow benchmark m5 docker-build clean

help:
	@grep -E '^[a-z0-9-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/ -/' | sort

setup:  ## create venv and install locked dependencies
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -r requirements.lock.txt
	$(VENV)/bin/pip install --no-deps -e .

lock:  ## regenerate requirements.lock.txt (needs uv)
	uv pip compile pyproject.toml --extra dev --python-version 3.11 -o requirements.lock.txt

generate-data:  ## synthetic batches (+ground truth + defect manifest) under data/raw/<profile>
	$(CLI) generate --profile $(PROFILE)

ingest:  ## bronze: ingest all raw batches (idempotent)
	$(CLI) ingest --profile $(PROFILE)

transform:  ## silver (validate/dedupe/MERGE) + gold (incremental) + data-quality checks
	$(CLI) transform --profile $(PROFILE)

train:  ## benchmark 3 models, freeze selection, log to MLflow, register + promote by rule
	$(CLI) train --profile $(PROFILE)

predict:  ## batch inference with the registered champion model -> gold.predictions
	$(CLI) predict --profile $(PROFILE)

monitor:  ## drift shift-experiment, realised accuracy, operational checks
	$(CLI) monitor --profile $(PROFILE)

test:  ## full test-suite (unit + Spark integration + end-to-end on the tiny profile)
	$(PY) -m pytest

test-fast:  ## unit tests only (no Spark end-to-end)
	$(PY) -m pytest -m "not slow"

lint:
	$(VENV)/bin/ruff check src tests

sql:  ## re-render sql/features/*.sql from the SQL builder
	$(CLI) sql

reproduce:  ## everything from scratch: generate -> 3 batches -> train/register/rollback -> monitor -> reports/
	$(CLI) experiment --profile $(PROFILE)

mlflow:  ## open the local MLflow UI (http://127.0.0.1:5000)
	$(VENV)/bin/mlflow ui --backend-store-uri sqlite:///$(CURDIR)/mlflow_store/$(PROFILE)/mlflow.db --port 5000

benchmark:  ## demo first (it writes reports/ itself), then tiny and m5 merge their rows into reports/pipeline_benchmark.csv
	$(CLI) experiment --profile demo
	$(CLI) experiment --profile tiny
	$(CLI) experiment --profile m5

m5:  ## secondary run on a real M5 subset (needs data/external/m5, see README)
	$(CLI) experiment --profile m5

docker-build:
	docker build -t retail-lakehouse:1.0.0 .

clean:
	rm -rf data/raw data/lakehouse mlflow_store data/run_reports .pytest_cache
