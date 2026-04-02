# ---------------------------------------------------------------------------
# Support-Ops OpenEnv — Dockerfile
# ---------------------------------------------------------------------------
FROM python:3.11-slim

# Non-root user for security
RUN adduser --disabled-password --gecos "" appuser

WORKDIR /app

# Install dependencies
COPY server/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy server source
COPY server/ .

# HuggingFace Spaces runs as non-root
RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
