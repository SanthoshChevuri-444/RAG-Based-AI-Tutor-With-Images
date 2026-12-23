FROM python:3.11-slim

WORKDIR /app

# Install system dependencies and Ollama
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    zstd \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL https://ollama.com/install.sh | sh

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and assets
COPY app/ ./app/
COPY static/ ./static/
COPY data/images.json ./data/images.json
COPY start.sh ./start.sh
RUN chmod +x ./start.sh

ENV OLLAMA_HOST=127.0.0.1:11434
ENV PORT=7860
EXPOSE 7860

CMD ["./start.sh"]
