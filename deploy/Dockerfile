FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
# CPU torch first: the default wheels bring several GB of CUDA libraries.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2" \
 && pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY api ./api
COPY models/probe.npz ./models/probe.npz
COPY data/eval/sample ./data/eval/sample

RUN useradd --create-home app && mkdir -p /home/app/.cache/huggingface && chown -R app /home/app
USER app

EXPOSE 8000
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
