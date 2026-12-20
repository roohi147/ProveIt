FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

LABEL org.opencontainers.image.source="https://github.com/roohi147/ProveIt"

WORKDIR /opt/proveit-ai
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY prompts ./prompts

RUN pip install --no-cache-dir .

WORKDIR /github/workspace
ENTRYPOINT ["proveit"]
CMD ["--help"]
