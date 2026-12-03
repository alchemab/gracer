# The base image is pinned by digest, since a tag such as 3.14-slim is re-pushed
# with new Python patches, Debian releases and security rebuilds. Dependabot
# keeps both FROM lines current; they must stay identical (see below).
FROM python:3.14.10-slim-trixie@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604 AS builder

# uv installs from uv.lock, so the image runs the dependency versions CI tests
# rather than whatever pip resolves on the day it is built.
COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /bin/uv

WORKDIR /app

COPY . .

# numba's compiled kernels go to a cache outside the venv, compiled for a
# generic CPU so the cache built here also matches the machine the image runs
# on (a host-specific cache would miss there and recompile on every run).
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    NUMBA_CACHE_DIR=/app/numba-cache \
    NUMBA_CPU_NAME=generic

# --locked, not --frozen, so an image is never built from a uv.lock out of
# date with pyproject.toml (CI checks the same).
# --no-editable installs gracer into the venv, so the database `db build` writes
# into the package (gracer/germline_db/database) lands inside .venv as well.
# compile_kernels() fills the numba cache, so a container loads the kernels
# instead of compiling them (python -I imports the venv's gracer, which holds
# the database, not the source tree in the working directory). The directory
# is left writable by every user: a kernel that misses the cache (another
# numba, a changed source) is compiled and saved, and under --user nowhere
# else is writable (HOME is /, the venv is root's), which failed the nw
# backend and any default run large enough to load the numba pre-classifier.
RUN uv sync --locked --no-dev --no-editable && \
    gracer db build --preset antibody && \
    python -I -c "from gracer.numbering.profile_nw import compile_kernels; compile_kernels()" && \
    chmod -R a+rwX "$NUMBA_CACHE_DIR" && \
    gracer validate

# Only the venv is carried over: uv, its download cache and the source tree stay
# in the builder. Same base image, since the venv's python links to its
# interpreter, and same path, since its scripts' shebangs are absolute.
FROM python:3.14.10-slim-trixie@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/numba-cache /app/numba-cache

ENV PATH="/app/.venv/bin:$PATH" \
    NUMBA_CACHE_DIR=/app/numba-cache \
    NUMBA_CPU_NAME=generic

WORKDIR /app

RUN gracer validate

ENTRYPOINT ["gracer"]
