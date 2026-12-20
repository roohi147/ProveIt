.PHONY: help sync lint format typecheck test test-unit test-live eval-smoke eval-full bench-small clean

UV ?= uv
PY ?= $(UV) run

help:
	@echo "Targets: sync, lint, format, typecheck, test, test-unit, test-live, eval-smoke, eval-full, bench-small, clean"

sync:
	$(UV) sync --dev --extra app --extra docs

lint:
	$(PY) ruff check src tests
	$(PY) ruff format --check src tests

format:
	$(PY) ruff check --fix src tests
	$(PY) ruff format src tests

typecheck:
	$(PY) mypy --strict src

test:
	$(PY) pytest -m "not live and not integration"

test-unit:
	$(PY) pytest tests/unit

test-integration:
	$(PY) pytest -m integration

test-live:
	$(PY) pytest -m live

eval-smoke:
	$(PY) proveit eval --smoke

eval-full:
	@echo "Full eval requires explicit confirmation (--yes) to protect free-tier quota."
	$(PY) proveit eval --full

bench-small:
	$(PY) proveit bench --small

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage coverage.xml dist build
