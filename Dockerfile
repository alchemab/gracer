FROM python:3.12-slim

# uv installs from uv.lock, so the image runs the dependency versions CI tests
# rather than whatever pip resolves on the day it is built.
COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /bin/uv

WORKDIR /app

COPY . .

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

RUN uv sync --frozen --no-dev --no-editable && \
    gracer db build --preset antibody && \
    gracer validate

ENTRYPOINT ["gracer"]
