FROM python:3.12-slim

WORKDIR /app

COPY . .

RUN pip install --no-cache-dir . && \
    airrnarci --build && \
    airrnarci --validate

ENTRYPOINT ["airrnarci"]
