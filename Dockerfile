# Imagen única de la API y del worker del DevOps Agent (Módulo 7).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FASTEMBED_CACHE_PATH=/data/fastembed \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app
RUN useradd --create-home --uid 10001 agente
COPY requirements.txt constraints.txt ./
# El pip de la imagen base (25.0.1) tiene vulnerabilidades conocidas al extraer archivos; se actualiza antes de usarlo.
RUN pip install --upgrade "pip>=26.2" && pip install -r requirements.txt
COPY . .
# Volúmenes con dueño no root: caché del modelo de embeddings e índice de ChromaDB.
RUN mkdir -p /data/fastembed /app/chroma_db && chown -R agente /data /app/chroma_db
USER agente

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
