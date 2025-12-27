# Churn Prediction Production Image
# Supports: API server, cron scheduler, and on-demand retraining

FROM python:3.10-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_CONCURRENT_DOWNLOADS=50

WORKDIR /app

# Install uv and git (git required for pip install from git)
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv

# Copy requirements
COPY requirements.txt .

# Install base deps (exclude churn_library line - it needs special handling)
RUN grep -v "churn_library" requirements.txt > requirements-base.txt && \
    uv pip install --system --target /root/.local -r requirements-base.txt

# Install churn_library with all its dependencies
RUN uv pip install --system --target /root/.local \
    "churn_library @ git+https://github.com/lcsig/customer_churn.git@main"

# --- Final stage ---
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/root/.local/bin:$PATH" \
    PYTHONPATH="/root/.local" \
    GIT_PYTHON_REFRESH=quiet

WORKDIR /app

# Install runtime dependencies (cron for scheduler, curl for healthcheck, libgomp for lightgbm)
RUN apt-get update && apt-get install -y --no-install-recommends cron curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /root/.local /root/.local

# Copy configuration
COPY config.yaml .
COPY config.py .

# Copy application code
COPY app.py .
COPY db_manager.py .
COPY retrain_pipeline.py .
COPY api_models.py .

# Copy templates for the dashboard UI
COPY templates/ templates/

# Copy cron configuration
COPY cron/retrain-cron /etc/cron.d/retrain-cron
RUN chmod 0644 /etc/cron.d/retrain-cron && \
    crontab /etc/cron.d/retrain-cron && \
    touch /var/log/cron.log

# Copy entrypoint script
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

# Expose the API port
EXPOSE 8080

ENTRYPOINT ["/entrypoint.sh"]

# Default: run the API
CMD ["api"]
