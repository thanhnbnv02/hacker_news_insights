FROM python:3.12-slim

# LightGBM's wheel links against OpenMP, which slim images don't ship.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

COPY . .
RUN uv sync --locked --no-dev

ENV PATH="/app/.venv/bin:$PATH"

# The API is the default; the daily job runs from the same image with
# `python -m hacker_news_insights.serving.score_new`.
CMD ["sh", "-c", "exec uvicorn api.fast:app --host 0.0.0.0 --port \"${PORT:-8080}\""]
