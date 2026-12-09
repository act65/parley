# Convenience targets. Each is also documented as a plain command in README.md.
COMPOSE := docker compose -f deploy/docker/compose.yaml

.PHONY: test test-all demo-local demo-docker docker-down demo-figure

test:          ## everyday suite (see TESTING.md)
	uv run pytest -q -m "not expensive"

test-all:      ## everything, including expensive tests
	uv run pytest -q --run-expensive

demo-local:    ## 4 local processes over HTTP, synthetic data; results in results/local
	uv run python scripts/launch_local.py --n-nodes 4 --results-dir results/local -- n_rounds=20

demo-docker:   ## 4 containers via docker compose, synthetic data; results in results/docker
	mkdir -p results/docker data
	HOST_UID=$$(id -u) HOST_GID=$$(id -g) GIT_COMMIT=$$(git rev-parse HEAD 2>/dev/null || echo unknown) \
		$(COMPOSE) up --build

docker-down:
	$(COMPOSE) down

SCALE ?= full
demo-figure:   ## headline FEMNIST figure from experiments/demo/results/$(SCALE) (SCALE=small|full; runs missing arms first)
	uv run python experiments/demo/run.py --scale $(SCALE)
	uv run --extra dev python experiments/demo/summarise.py --tag $(SCALE)
	uv run --extra dev python experiments/demo/plot.py --tag $(SCALE)
