FROM python:3.13-slim

LABEL authors="AZS"

ENV PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1 \
    SEMANTIC_NLU_HOST=0.0.0.0 \
    SEMANTIC_NLU_PORT=5006 \
    SEMANTIC_NLU_DATA_DIR=/app/data_goc \
    SEMANTIC_NLU_INTENT_MODEL_DIR=/app/models/intent \
    SEMANTIC_NLU_NER_MODEL_DIR=/app/models/ner \
    SEMANTIC_NLU_TOP_N_CANDIDATES=3 \
    SEMANTIC_NLU_DEVICE=auto

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
        git \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN python -m pip install --upgrade pip setuptools wheel \
    && pip install -r requirements.txt

COPY semantic_nlu ./semantic_nlu
COPY normalizer ./normalizer
COPY data_goc ./data_goc
COPY models ./models

EXPOSE 5006

CMD ["python", "-m", "semantic_nlu.app", "--host", "0.0.0.0", "--port", "5006"]
