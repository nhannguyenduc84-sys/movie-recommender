.PHONY: setup test lint eda data lock baselines
setup:
	uv venv --python 3.10 .venv && uv pip install -p .venv -e ".[dev]"
test:
	.venv/bin/pytest -q
lint:
	.venv/bin/ruff check src tests scripts
eda:
	.venv/bin/python scripts/eda_ml1m.py

# Phase 1 pipeline: make data DS=ml-1m   (needs TMDB cache or .env key)
DS ?= ml-1m
data:
	.venv/bin/python scripts/make_data.py --ds $(DS)

# Regenerate uv.lock after editing pyproject.toml dependencies (commit the result)
lock:
	uv lock

# Phase 2: tune on meta, score val -> results/baselines_{ds}_{protocol}.csv (+ summary). Test is NOT run here.
baselines:
	PYTHONPATH=src .venv/bin/python scripts/run_baselines.py --ds $(DS)
	.venv/bin/python scripts/summarize_baselines.py $(DS)
