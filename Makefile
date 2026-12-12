.PHONY: install fetch train test lint clean

install:
	uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt -e .

fetch:
	.venv/bin/python scripts/fetch_data.py --config configs/training.yaml

train:
	.venv/bin/python -m credit_risk.cli train --config configs/training.yaml

test:
	.venv/bin/pytest -v

lint:
	.venv/bin/ruff check src scripts tests

clean:
	rm -rf data/raw data/processed models reports .pytest_cache .ruff_cache
