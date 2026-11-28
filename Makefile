.PHONY: install test lint format clean run-api run-ui demo

install:
	pip install -e ".[dev]"

test:
	pytest tests/ -v

lint:
	ruff check src/ tests/
	ruff format --check src/ tests/

format:
	ruff format src/ tests/
	ruff check --fix src/ tests/

demo:
	python scripts/demo_phase0.py

run-api:
	uvicorn geolocator.api.main:app --host 0.0.0.0 --port 8000 --reload

run-ui:
	streamlit run src/geolocator/ui/app.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
