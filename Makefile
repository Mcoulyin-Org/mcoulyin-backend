# One-line commands. Run `make` or `make help` to list them.
.DEFAULT_GOAL := help
SHELL := /bin/bash

API_URL ?= http://localhost:8000
DOCS    ?= data/docs
Q       ?= Que prévoit la loi sur le contrat de travail à durée déterminée ?
FAST_TESTS  := not ocr and not tokenizer and not embedder and not reranker
MODEL_TESTS := ocr or tokenizer or embedder or reranker

.PHONY: help dev env install up down restart logs ps health ingest ask stream docs models \
        test test-models lint format check eval clean reset scrape verify build fixture index \
        fetch-index fresh-clone-check corpus

help: ## List the commands
	@grep -hE '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | \
		awk -F':.*## ' '{printf "  \033[36mmake %-12s\033[0m %s\n", $$1, $$2}'

## --- Run --------------------------------------------------------------------

dev: env up health ## Create .env if missing, build and start the stack, wait for health

env: ## Create .env with fresh secrets (never overwrites)
	@scripts/init_env.sh

up: ## Build and start the API + Qdrant containers
	mkdir -p data/pdf  # else Docker creates the mount source as root on a fresh clone
	docker compose up -d --build

down: ## Stop the containers (data kept)
	docker compose down

restart: ## Restart the containers
	docker compose restart

logs: ## Follow the API logs
	docker compose logs -f app

ps: ## Show container status
	docker compose ps

health: ## Wait for the API and print its health
	@scripts/wait_healthy.sh $(API_URL)

## --- Use --------------------------------------------------------------------

ingest: ## Upload a folder: make ingest DOCS=data/docs
	@API_URL=$(API_URL) scripts/ingest.sh $(DOCS)

ask: ## Ask a question: make ask Q="Quand le club a-t-il été fondé ?"
	@curl -sS $(API_URL)/api/v1/chat -H 'content-type: application/json' \
		-H "Authorization: Bearer $$(grep '^API_KEY=' .env | cut -d= -f2-)" \
		-d "$$(python3 -c 'import json,sys; print(json.dumps({"message": sys.argv[1]}))' "$(Q)")" | python3 -m json.tool

stream: ## Stream an answer (SSE): make stream Q="..."
	@curl -sSN $(API_URL)/api/v1/chat -H 'content-type: application/json' \
		-H "Authorization: Bearer $$(grep '^API_KEY=' .env | cut -d= -f2-)" \
		-d "$$(python3 -c 'import json,sys; print(json.dumps({"message": sys.argv[1], "stream": True}))' "$(Q)")"

docs: ## List indexed documents
	@curl -sS $(API_URL)/api/v1/documents -H "X-Admin-Key: $$(grep '^ADMIN_API_KEY=' .env | cut -d= -f2-)" | python3 -m json.tool

## --- Corpus -----------------------------------------------------------------

scrape: ## Download the JO PDFs (FR + AR, 2020-2026) into data/pdf, resumable
	uv run python scripts/jo_scrape.py

verify: ## Prove the collection is complete and its text readable: data/verify/report.md
	uv run python scripts/jo_verify.py

build: ## Chunk every issue into passages: data/passages/*.jsonl + build_report.md
	uv run python scripts/jo_build.py

fixture: ## 20 issue pairs of passages for the other slices: data/fixtures/passages_20.jsonl
	uv run python scripts/jo_build.py --sample 20

index: ## Embed passages (cached .npy vectors) and upsert dense + BM25 into Qdrant
	uv run python scripts/jo_index.py

fetch-index: ## Fetch corpus release (INDEX_RELEASE=h4.2-corpus-layout) or Qdrant tarball (INDEX_URL=...)
	uv run python scripts/fetch_index.py

fresh-clone-check: ## Reproducibility check in a clean /tmp clone (use FRESH_ARGS="..." for flags)
	@scripts/fresh_clone_check.sh $(FRESH_ARGS)

corpus: scrape build index ## Scrape, build passages, and index into Qdrant

## --- Develop ----------------------------------------------------------------

install: ## Install Python deps locally (uv)
	uv sync --locked

models: install ## Download the model files into ./models (for model tests and eval)
	MODELS_DIR=$(CURDIR)/models uv run python scripts/download_models.py

test: install ## Fast tests (no model files)
	uv run pytest -m "$(FAST_TESTS)"

test-models: models ## Tests that need the model files
	MODELS_DIR=$(CURDIR)/models TESSDATA_PREFIX=$(CURDIR)/models/tessdata uv run pytest -m "$(MODEL_TESTS)"

lint: ## Ruff lint + format check
	uv run ruff check . && uv run ruff format --check .

format: ## Auto-fix lint and format
	uv run ruff check --fix . && uv run ruff format .

check: ## What CI runs: lock check, lint, fast tests
	uv lock --check && $(MAKE) --no-print-directory lint test

eval: models ## Retrieval eval with real models (in-memory Qdrant)
	MODELS_DIR=$(CURDIR)/models TESSDATA_PREFIX=$(CURDIR)/models/tessdata uv run python -m eval.run_eval --label local

## --- Clean ------------------------------------------------------------------

clean: ## Stop the stack, DELETE its volumes (index, stored docs), remove caches
	docker compose down -v
	find . -type d \( -name __pycache__ -o -name .pytest_cache -o -name .ruff_cache \) -not -path './.venv/*' -prune -exec rm -rf {} +
	rm -rf build dist *.egg-info

reset: ## Like clean, plus DELETE the local image, ./models and .venv (asks first)
	@read -p "Delete the Qdrant index, stored documents, image, ./models and .venv? [y/N] " a && [[ $$a == y ]]
	$(MAKE) --no-print-directory clean
	docker compose down --rmi local
	rm -rf models .venv
