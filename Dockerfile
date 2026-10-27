FROM python:3.9-slim

RUN apt-get update && apt-get install -y patch git && rm -rf /var/lib/apt/lists/*

# Erstelle das Verzeichnis und kopiere die lokalen Dateien hinein
RUN mkdir -p /testbed
COPY . /testbed

WORKDIR /testbed
