FROM python:3.12-slim AS builder

# uv installs from uv.lock, so the image runs the dependency versions CI tests
# rather than whatever pip resolves on the day it is built.
COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /bin/uv

WORKDIR /app

COPY . .

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

# --no-editable installs gracer into the venv, so the database `db build` writes
# into the package (gracer/germline_db/database) lands inside .venv as well.
RUN uv sync --frozen --no-dev --no-editable && \
    gracer db build --preset antibody && \
    gracer validate

# Only the venv is carried over: uv, its download cache and the source tree stay
# in the builder. Same base image, since the venv's python links to its
# interpreter, and same path, since its scripts' shebangs are absolute.
FROM python:3.12-slim

COPY --from=builder /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:$PATH"

WORKDIR /app

RUN gracer validate

ENTRYPOINT ["gracer"]
