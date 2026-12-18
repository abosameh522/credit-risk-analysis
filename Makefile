.PHONY: install fetch train serve test lint clean

install:
	uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt -e .

fetch:
	.venv/bin/python scripts/fetch_data.py --config configs/training.yaml

train:
	.venv/bin/python -m credit_risk.cli train --config configs/training.yaml

serve:
	.venv/bin/python -m credit_risk.cli serve --host 0.0.0.0 --port 8000

test:
	.venv/bin/pytest -v --cov=credit_risk --cov-report=term-missing

lint:
	.venv/bin/ruff check src scripts tests

clean:
	rm -rf data/raw data/processed models .pytest_cache .ruff_cache .coverage htmlcov
