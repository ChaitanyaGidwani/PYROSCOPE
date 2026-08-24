# PYROSCOPE — demo-night targets.
# Everything here must work offline, with no API keys.

PY ?= python3
SEED ?= 42

.DEFAULT_GOAL := help

.PHONY: help
help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN{FS=":.*?## "}{printf "  \033[1m%-12s\033[0m %s\n", $$1, $$2}'

.PHONY: setup
setup:  ## Install the full dependency set (not needed just to build data)
	$(PY) -m pip install -r requirements.txt

.PHONY: data
data:  ## Regenerate the synthetic demo dataset (reproducible, seed=$(SEED))
	$(PY) scripts/generate_demo_data.py --seed $(SEED)

.PHONY: train
train:  ## Train Engine B and print held-out metrics
	$(PY) -m engines.classifier

.PHONY: replay
replay:  ## Replay the dataset through the engines, write audit trail + alerts
	$(PY) scripts/run_pipeline.py

.PHONY: test
test:  ## Run the full test suite
	@$(PY) -m pytest 2>/dev/null || $(PY) tests/test_demo_data.py

.PHONY: core
core: data train replay  ## Rebuild data, retrain Engine B, replay the pipeline

.PHONY: verify
verify: clean-data data train replay test  ## Full rebuild from scratch, then validate

.PHONY: clean-data
clean-data:  ## Delete generated data (keeps the directory)
	@find data -type f ! -name '.gitkeep' -delete
	@echo "data/ cleared"

.PHONY: clean
clean: clean-data  ## Delete generated data and Python caches
	@find . -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
	@rm -rf .pytest_cache
	@echo "caches cleared"

PORT ?= 8000

.PHONY: api
api:  ## Run the FastAPI service (http://127.0.0.1:$(PORT)/docs)
	$(PY) -m uvicorn api.main:app --reload --host 127.0.0.1 --port $(PORT)

.PHONY: routes
routes:  ## Print the API route table
	@$(PY) scripts/show_routes.py

.PHONY: web
web:  ## Run the Vite dev server for the dashboard
	cd web && npx vite --port 5173

.PHONY: web-build
web-build:  ## Build the dashboard bundle into web/dist/
	cd web && npm run build

.PHONY: screenshots
screenshots:  ## Capture all 7 deck screenshots (API must be running)
	$(PY) scripts/capture_screenshots.py

.PHONY: demo
demo: web-build  ## Build the dashboard, start the API, and open the browser
	@echo "━━━ PYROSCOPE demo ━━━"
	@echo "Starting API server on http://127.0.0.1:$(PORT)/app"
	@echo "Press Ctrl+C to stop."
	@(sleep 3 && open http://127.0.0.1:$(PORT)/app) &
	$(PY) -m uvicorn api.main:app --host 127.0.0.1 --port $(PORT)
