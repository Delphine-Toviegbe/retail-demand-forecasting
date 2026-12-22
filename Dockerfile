FROM python:3.12-slim

# LightGBM needs the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# Dependencies first, so this layer is reused when only the code changes.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-default-groups --no-install-project

COPY src ./src
RUN uv sync --frozen --no-default-groups

RUN useradd --create-home api
USER api

ENV PATH="/app/.venv/bin:$PATH" \
    MODEL_DIR=/app/artifacts
EXPOSE 8000

CMD ["uvicorn", "demand_forecasting.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
