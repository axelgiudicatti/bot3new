FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencias del sistema necesarias para compilar lightgbm/psycopg2, etc.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

RUN mkdir -p /app/data/logs /app/data/models

# Usuario no-root por seguridad
RUN useradd --create-home botuser && chown -R botuser:botuser /app
USER botuser

# El comando por defecto corre el bot en modo paper; se sobreescribe en
# docker-compose.yml según el servicio (bot vs dashboard).
CMD ["python", "-m", "scheduler.run_bot", "--mode", "paper"]
