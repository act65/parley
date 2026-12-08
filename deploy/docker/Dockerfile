# One image for every node. Build context: the repo root.
#   docker compose -f deploy/docker/compose.yaml up --build
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /uvx /bin/

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    JAX_PLATFORMS=cpu \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp

WORKDIR /app

# Dependencies first (cached layer), from the lockfile, without the dev extra.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project

COPY parley ./parley
COPY configs ./configs
COPY deploy/docker/entrypoint.sh /usr/local/bin/parley-node
RUN uv sync --frozen && chmod 755 /usr/local/bin/parley-node && mkdir -p /app/results && chmod 777 /app/results

# The commit is recorded in every result file (parley/provenance.py reads it when git is absent).
ARG GIT_COMMIT=unknown
ENV PARLEY_GIT_COMMIT=$GIT_COMMIT

EXPOSE 5000
ENTRYPOINT ["/usr/local/bin/parley-node"]
