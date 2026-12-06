PYTHON ?= .venv/Scripts/python.exe
PYTEST ?= .venv/Scripts/pytest.exe

.PHONY: install test lint run docker

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTEST)

lint:
	$(PYTHON) -m ruff check src tests

run:
	$(PYTHON) -m uvicorn sentinelai.api.app:app --reload

docker:
	docker build -t sentinelai-x:v2 .
