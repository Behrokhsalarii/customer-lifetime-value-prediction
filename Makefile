# Makefile — Customer Lifetime Value
# Single entry points for the common workflows (R12: one command to reproduce).

PYTHON ?= python3

.PHONY: help install run run-fast test lint clean data notebook

help:
	@echo "CLV project targets:"
	@echo "  make install     install dependencies"
	@echo "  make data        download + verify the UCI dataset"
	@echo "  make run         full pipeline (downloads data on first run)"
	@echo "  make run-fast    full pipeline with slim validation (CI)"
	@echo "  make test        run the SYNTHETIC-data test suite"
	@echo "  make lint        ruff lint"
	@echo "  make notebook    execute the end-to-end notebook"
	@echo "  make clean       remove generated outputs"

install:
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) scripts/download_data.py

run:
	PYTHONPATH=src $(PYTHON) scripts/run_pipeline.py

run-fast:
	PYTHONPATH=src $(PYTHON) scripts/run_pipeline.py --fast

test:
	PYTHONPATH=src $(PYTHON) -m pytest tests/ -q

lint:
	$(PYTHON) -m ruff check src scripts tests

notebook:
	PYTHONPATH=src $(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace notebooks/Customer_Lifetime_Value.ipynb

clean:
	rm -rf outputs/* data/interim/*.csv data/interim/*.json src/outputs
	find . -type d -name __pycache__ -exec rm -rf {} +
