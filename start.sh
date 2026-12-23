#!/usr/bin/env bash
set -e

ollama serve &

echo "Waiting for Ollama..."
until curl -sf http://127.0.0.1:11434/api/tags >/dev/null; do
  sleep 1
done

ollama pull nomic-embed-text
ollama pull llama3.2:3b

exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-7860}"
