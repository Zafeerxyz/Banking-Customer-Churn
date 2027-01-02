
# Stage 1: Build dependencies
FROM python:3.13-slim AS builder

WORKDIR /build

COPY requirements-api.txt .

RUN pip install --no-cache-dir --prefix=/install \
    -r requirements-api.txt


# Stage 2: Runtime
FROM python:3.13-slim AS runtime

WORKDIR /app

# Copy installed dependencies from builder
COPY --from=builder /install /usr/local

# Copy application source code
COPY api ./api
COPY src ./src

# Create a non-root user
RUN useradd --create-home appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=5)"


CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
