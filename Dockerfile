# The base image is pinned by digest, since a tag such as 3.14-slim is re-pushed
# with new Python patches, Debian releases and security rebuilds. Dependabot
# keeps both FROM lines current; they must stay identical (see below).
FROM python:3.14.10-slim-trixie@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604 AS builder

# uv installs from uv.lock, so the image runs the dependency versions CI tests
# rather than whatever pip resolves on the day it is built.
COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /bin/uv

WORKDIR /app

# numba's compiled kernels go to a cache outside the venv, compiled for a
# generic CPU so the cache built here also matches the machine the image runs
# on (a host-specific cache would miss there and recompile on every run).
# The database goes to /db rather than into the package, so users can mount a
# named volume there and a `gracer db build` run against it persists. The image
# ships none, as a pip install ships none: users build the one they need.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    NUMBA_CACHE_DIR=/app/numba-cache \
    NUMBA_CPU_NAME=generic \
    GRACER_DB_DIR=/db

# The dependencies are installed in a layer of their own, from the lockfile
# alone, so an edit to gracer's source reuses it rather than reinstalling them.
# The cache mount keeps uv's downloaded wheels between local builds (it is
# never part of the image); UV_LINK_MODE=copy is what lets uv install from a
# cache on another filesystem. --locked, not --frozen, so an image is never
# built from a uv.lock out of date with pyproject.toml (CI checks the same).
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

COPY . .

# --no-editable installs gracer into the venv, since the source tree stays in
# the builder. The test suites the wheels ship (pandas, numba, numpy, pyhmmer,
# pyarrow: ~80 MB with their bytecode) are deleted: nothing at runtime imports
# them, only numba's own developer tools do. `testing` packages are kept, since
# numpy and pandas import those. compile_kernels() fills the numba cache, so a
# container loads the kernels instead of compiling them (python -I imports the
# venv's gracer, not the source tree in the working directory); it loads
# profiles, so a database is built for it and for `gracer validate`, then left
# behind in this stage. The cache is left writable by every user: a kernel that misses it
# (another numba, a changed source) is compiled and saved, and under --user
# nowhere else is writable (HOME is /, the venv is root's), which failed the nw
# backend and any default run large enough to load the numba pre-classifier.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable && \
    find /app/.venv/lib -depth -type d -name tests -path '*/site-packages/*' -exec rm -rf {} + && \
    gracer db build --preset antibody && \
    python -I -c "from gracer.numbering.profile_nw import compile_kernels; compile_kernels()" && \
    chmod -R a+rwX "$NUMBA_CACHE_DIR" && \
    gracer validate

# Only the venv and the numba cache are carried over: uv, its download cache,
# the source tree and the database stay in the builder. Same base image,
# since the venv's python links to its interpreter, and same path, since its
# scripts' shebangs are absolute.
FROM python:3.14.10-slim-trixie@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/numba-cache /app/numba-cache

ENV PATH="/app/.venv/bin:$PATH" \
    NUMBA_CACHE_DIR=/app/numba-cache \
    NUMBA_CPU_NAME=generic \
    GRACER_DB_DIR=/db

# tini runs as PID 1 and passes docker stop's SIGTERM on to gracer, which as
# PID 1 itself would ignore it and be killed only after 10 s; with it in the
# image, users need no --init. /db starts empty and writable by every user, so
# a `db build` run under --user can write it (a volume mounted there takes its
# mode from it).
RUN apt-get update && \
    apt-get install -y --no-install-recommends tini && \
    rm -rf /var/lib/apt/lists/* && \
    mkdir -m a+rwx /db && \
    gracer --version

# Users mount their files here, so relative paths need no -w.
WORKDIR /data

ENTRYPOINT ["tini", "--", "gracer"]
