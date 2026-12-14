# Optional clean build. Use repository root as build context. Do not include private inputs.
FROM python:3.11.18-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl ca-certificates libgomp1 libgl1 libglib2.0-0 xz-utils \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-*.txt ./
COPY cascade ./cascade
COPY hpc/data.sha256 hpc/resume_probe.py hpc/summarize.py ./hpc/
COPY pilot06/*.py pilot06/install.sh ./pilot06/
RUN bash pilot06/install.sh
ENV PATH=/app/.venv-pilot06/bin:$PATH PYTHONUNBUFFERED=1
CMD ["python", "-m", "pilot06", "--help"]
