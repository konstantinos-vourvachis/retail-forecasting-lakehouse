# Reproducible local runtime: Python 3.11 + OpenJDK 17 + locked dependencies.
FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps make \
    && rm -rf /var/lib/apt/lists/*
ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64 PYTHONUNBUFFERED=1 RETAIL_PROFILE=demo
WORKDIR /app
COPY requirements.lock.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.lock.txt
COPY . .
RUN pip install --no-cache-dir --no-deps -e .
# `make reproduce` downloads the Delta jars from Maven Central at first Spark start.
CMD ["make", "reproduce", "PYTHON=python", "VENV=/usr/local"]
