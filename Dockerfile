# =============================================================================
# Stage 1: Build -- install dependencies with uv
# =============================================================================
FROM python:3.13-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

WORKDIR /app

# Copy dependency manifests first for layer caching.
COPY pyproject.toml uv.lock ./

# Install production dependencies only (skip dev group, skip project itself).
RUN uv sync --frozen --no-dev --no-install-project

# Copy the full application source.
COPY . .

# Register the project itself (no deps re-resolved).
RUN uv sync --frozen --no-dev

# =============================================================================
# Stage 2: Runtime -- slim image with only what's needed
# =============================================================================
FROM python:3.13-slim AS runtime

WORKDIR /app

# Create a non-root user.
RUN groupadd --system app && useradd --system --gid app --create-home app

# Copy the virtual environment and application code from the builder.
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app /app

# Use the venv's Python by default.
ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Create log directory owned by the app user.
RUN mkdir -p /app/logs && chown -R app:app /app/logs

USER app

# Health check port (configurable via HEALTH_PORT env var).
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8080/health')"]

CMD ["python", "run_bot.py"]
