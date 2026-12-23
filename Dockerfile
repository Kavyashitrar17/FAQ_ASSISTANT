FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf_cache

# CPU-only PyTorch first: the default wheel pulls ~2 GB of CUDA libraries
# that a CPU container never uses.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Bake the search indexes and both models into the image so the container
# starts without any download or manual ingestion step.
RUN python -m ingestion.ingest \
 && python -c "from sentence_transformers import CrossEncoder; from backend.config import settings; CrossEncoder(settings.reranker_model)"

EXPOSE 8000 8501

# Default: the API. docker-compose runs a second container for the UI.
CMD ["uvicorn", "backend.api:app", "--host", "0.0.0.0", "--port", "8000"]
