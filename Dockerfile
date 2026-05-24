FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY server.py .
COPY src/ src/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

EXPOSE 1300

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:1300/health')" || exit 1

STOPSIGNAL SIGTERM

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "1300", \
     "--workers", "1", "--timeout-keep-alive", "300", "--limit-concurrency", "20"]
