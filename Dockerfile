# syntax=docker/dockerfile:1.7
#
# platform-help image.
#
#   base  — code, Python environment and the vendored hbk extractor;
#   image — base plus the database and the ColBERT/sparse sidecar built from
#           the platform help archives (the published image).
#
# The data stage is not built in CI: help archives are not in the repository.
# Build the database first (see README), then build the default target.

ARG RUST_IMAGE=rust:1.89-slim-bookworm
ARG PYTHON_IMAGE=python:3.13-slim-bookworm


FROM ${RUST_IMAGE} AS extractor

WORKDIR /build
COPY vendor/html-parser/Cargo.toml vendor/html-parser/Cargo.lock ./
COPY vendor/html-parser/src ./src
RUN cargo build --release --locked \
    && strip target/release/html-parser


FROM ${PYTHON_IMAGE} AS python-deps

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install .


FROM ${PYTHON_IMAGE} AS base

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PLATFORM_HELP_DB=/data/db \
    PLATFORM_HELP_SIDECAR=/data/sidecar \
    PLATFORM_HELP_EMBED_URL=http://192.168.1.99:60174

COPY --from=python-deps /opt/venv /opt/venv
COPY --from=extractor /build/target/release/html-parser /usr/local/bin/html-parser
COPY docker/entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod 0755 /usr/local/bin/docker-entrypoint.sh

EXPOSE 8000
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]


FROM base AS image

COPY data/db /data/db
COPY data/sidecar /data/sidecar
