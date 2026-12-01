.DEFAULT_GOAL := all
.PHONY: setup lint typecheck test smoke data strength cracks sensor report api dashboard demo all

UV ?= uv
RUN := $(UV) run --locked
DATASET ?= all

all: lint typecheck test smoke

setup:
	$(UV) sync --locked

lint:
	$(RUN) ruff check
	$(RUN) ruff format --check

typecheck:
	$(RUN) mypy

test:
	$(RUN) pytest -m "not slow" --cov --cov-report=term-missing

smoke:
	$(RUN) pytest -m smoke

data:
	$(RUN) baulens data download $(DATASET)

strength:
	$(RUN) baulens strength train
	$(RUN) baulens strength evaluate

cracks:
	$(RUN) baulens cracks train
	$(RUN) baulens cracks evaluate
	$(RUN) baulens cracks export
	$(RUN) baulens cracks benchmark

sensor:
	$(RUN) baulens sensor train
	$(RUN) baulens sensor evaluate

report:
	$(RUN) baulens report compare

api:
	$(RUN) baulens api serve

dashboard:
	cd apps/dashboard && $(RUN) streamlit run app.py

demo:
	docker compose --profile demo up --build
