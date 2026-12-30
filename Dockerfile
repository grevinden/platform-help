# syntax=docker/dockerfile:1.7
#
# platform-help image.
#
#   base  — code, Python environment and the vendored hbk extractor;
#   image — base plus the database and the ColBERT/sparse sidecar assembled
#           from the per-version data images (the published image).
#
# The final assembly copies precomputed vectors; it never calls the embedding
# service.  Publish the data images first (docker/Dockerfile.data), then build the
# default target.  The data stages are not built in CI.

ARG RUST_IMAGE=rust:1.89-slim-bookworm
ARG PYTHON_IMAGE=python:3.13-slim-bookworm

# Data volumes, one tag per platform version.
ARG DATA_IMAGE=ghcr.io/grevinden/platform-help-data
ARG DATA_VERSION_1=8.3.10.2772
ARG DATA_VERSION_2=8.3.18.1959
ARG DATA_VERSION_3=8.3.27.2490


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

# Links the published package to this repository in ghcr.
LABEL org.opencontainers.image.source="https://github.com/grevinden/platform-help"

EXPOSE 8000
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]


FROM ${DATA_IMAGE}:${DATA_VERSION_1} AS data1
FROM ${DATA_IMAGE}:${DATA_VERSION_2} AS data2
FROM ${DATA_IMAGE}:${DATA_VERSION_3} AS data3

FROM base AS image

ARG DATA_VERSION_1
ARG DATA_VERSION_2
ARG DATA_VERSION_3

# Each volume is a read-only copy; the assembly is a graph merge plus a vector
# copy, so the whole image is reproducible without the embedding service.
COPY --from=data1 /data /volumes/${DATA_VERSION_1}
COPY --from=data2 /data /volumes/${DATA_VERSION_2}
COPY --from=data3 /data /volumes/${DATA_VERSION_3}
RUN platform-help build --offline \
        --data /volumes/${DATA_VERSION_1} \
        --data /volumes/${DATA_VERSION_2} \
        --data /volumes/${DATA_VERSION_3} \
        --db /data/db --sidecar /data/sidecar \
    && rm -rf /volumes
