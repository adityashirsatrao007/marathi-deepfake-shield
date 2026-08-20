FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libsndfile1 ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# Install CPU torch first (huge CUDA wheels don't fit a slim API container, and
# the scoring service is fine on CPU) then the rest.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2" "torchaudio>=2.3" \
 && pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY api ./api
COPY data/eval/sample ./data/eval/sample

EXPOSE 8000

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]