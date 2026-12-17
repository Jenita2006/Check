FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to avoid downloading NVIDIA CUDA packages
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 || \
    pip install --no-cache-dir torch==2.15.0

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

# Install pinned lettucedect commit with --no-deps to avoid rag-fact-checker / openai / python-dotenv conflicts
RUN pip install --no-cache-dir --no-deps \
    "lettucedetect @ git+https://github.com/KRLabsOrg/LettuceDetect.git@af01c274172b18125b788df22d925c570cb99777"

COPY backend /app/backend

ENV PYTHONPATH=/app/backend

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
