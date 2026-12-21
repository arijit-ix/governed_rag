.DEFAULT_GOAL := help
PY ?= python
CONFIG ?= configs/regulatory_accounting.yaml
EVAL_MODE ?= offline
EVAL_CORPUS ?= data/corpus
GOLDEN_SET ?= src/evals/golden_set.jsonl
BASELINE ?= src/evals/baseline.json

.PHONY: help install dev test lint fmt migrate revision ingest eval eval-live eval-baseline ann-up ann-down

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

install:  ## Install the package with dev extras
	$(PY) -m pip install -e ".[dev]"

dev:  ## Run the API with autoreload
	$(PY) -m uvicorn src.api.main:app --reload --port 8000

test:  ## Run unit tests
	$(PY) -m pytest -q

lint:  ## Lint the codebase
	$(PY) -m ruff check .

fmt:  ## Format the codebase
	$(PY) -m ruff format .

migrate:  ## Apply Alembic migrations
	$(PY) -m alembic upgrade head

revision:  ## Create a migration (make revision m="message")
	$(PY) -m alembic revision --autogenerate -m "$(m)"

ingest:  ## Run the ingestion pipeline
	$(PY) -m src.ingestion.pipeline --config $(CONFIG)

eval:  ## Run the golden-set harness (EVAL_MODE=offline|live) and enforce the gate
	$(PY) -m src.evals.harness \
		--mode $(EVAL_MODE) \
		--config $(CONFIG) \
		--golden-set $(GOLDEN_SET) \
		--baseline $(BASELINE) \
		--corpus $(EVAL_CORPUS)

eval-live:  ## Run the golden set against the live Agent Retrieval index
	$(PY) -m src.evals.harness \
		--mode live \
		--config $(CONFIG) \
		--golden-set $(GOLDEN_SET) \
		--baseline $(BASELINE)

eval-baseline:  ## Re-measure and write the committed offline baseline
	$(PY) -m src.evals.harness \
		--mode offline \
		--config $(CONFIG) \
		--golden-set $(GOLDEN_SET) \
		--baseline $(BASELINE) \
		--corpus $(EVAL_CORPUS) \
		--update-baseline

ann-up:  ## Create the optional ScaNN ANN index for the active version
	$(PY) -m src.adapters.search.ann up --config $(CONFIG)

ann-down:  ## Delete the optional ScaNN ANN index (keeps the Collection + Data Objects)
	$(PY) -m src.adapters.search.ann down --config $(CONFIG)
