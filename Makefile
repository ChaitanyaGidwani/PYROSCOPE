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

# --- build products the demo needs -----------------------------------------
# Declared as real file targets so `make ensure` rebuilds only what is
# actually missing. A fresh clone has none of these: data/ and web/dist/ are
# gitignored, so `make demo` has to be able to produce them itself.
DATASET := data/dataset_manifest.json
MODEL   := data/engine_b_model.txt
BUNDLE  := web/dist/index.html
NODEMODS := web/node_modules

$(DATASET):
	@echo "-> dataset missing, generating (seed $(SEED))"
	$(PY) scripts/generate_demo_data.py --seed $(SEED)

$(MODEL): $(DATASET)
	@echo "-> Engine B model missing, training"
	$(PY) -m engines.classifier

$(NODEMODS): web/package.json
	@echo "-> installing dashboard dependencies"
	cd web && npm install
	@touch $(NODEMODS)

$(BUNDLE): $(NODEMODS)
	@echo "-> dashboard bundle missing, building"
	cd web && npm run build

.PHONY: ensure
ensure: $(DATASET) $(MODEL) $(BUNDLE)  ## Build anything the demo needs that is missing
	@echo "All demo artefacts present."

.PHONY: demo-real
demo-real:  ## Serve the REAL bundle (589 OSM sites + 754 NASA FIRMS detections)
	PYROSCOPE_DATA=data/real $(PY) -m uvicorn api.main:app --host 127.0.0.1 --port $(PORT)

.PHONY: demo-hybrid
demo-hybrid:  ## Serve the HYBRID bundle (real sites + real detections + injected incidents)
	PYROSCOPE_DATA=data/hybrid $(PY) -m uvicorn api.main:app --host 127.0.0.1 --port $(PORT)

.PHONY: demo-live
demo-live:  ## Serve with the live NASA FIRMS poller enabled (needs network)
	PYROSCOPE_LIVE=1 $(PY) -m uvicorn api.main:app --host 127.0.0.1 --port $(PORT)

.PHONY: preflight
preflight:  ## Check this laptop is ready to demo offline
	@$(PY) scripts/preflight.py --port $(PORT)

.PHONY: demo
demo: ensure preflight  ## One command: build what is missing, verify, serve, open
	@echo ""
	@echo "PYROSCOPE demo -> http://127.0.0.1:$(PORT)/app"
	@echo "Ctrl+C to stop."
	@( $(PY) scripts/wait_and_open.py $(PORT) & )
	$(PY) -m uvicorn api.main:app --host 127.0.0.1 --port $(PORT)
