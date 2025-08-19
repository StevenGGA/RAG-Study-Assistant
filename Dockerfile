FROM python:3.11-slim

WORKDIR /app

# System deps (git for HF, build-essential for some wheels)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

ENV CHROMA_DIR=/app/.chromadb
ENV EMBEDDING_MODEL=all-MiniLM-L6-v2
ENV LLM_MODEL_NAME=google/flan-t5-small
ENV TOP_K=4
ENV MAX_CONTEXT_CHARS=3000

EXPOSE 8000
CMD ["uvicorn", "src.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
