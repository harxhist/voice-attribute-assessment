# Caller Attribute Inference service (OPERATIONS §2.1, ADR-0010).
# No apt layer: PyAV bundles FFmpeg (ADR-0004) and librosa/numba are not
# installed, so no JIT cache is needed either (PLAN §12 A-004).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
# CPU-only torch first (no CUDA libraries), then the pinned requirements.
RUN pip install torch==2.15.0 torchaudio==2.11.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

COPY scripts/ scripts/
# Baked public weights at pinned HF revisions (ADR-0010); needs internet here.
RUN python -m scripts.download_models --dest /models

COPY app/ app/
# Bake the int8 ONNX age/gender graph: the default runtime (README < 500 ms
# target; ADR-0007's last mitigation). Needs app/ and the downloaded weights;
# must run before the smoke load below, which exercises the ONNX path.
RUN python -m scripts.export_onnx --model-dir /models
COPY docs/contract/ docs/contract/
# Fail the build if any model cannot load from /models.
RUN MODEL_DIR=/models python -m scripts.smoke --load-only

RUN useradd --system --uid 10001 app
USER app

# Offline runtime (ADR-0010); caches land on the tmpfs, reports on the volume.
# Threads are pinned because os.cpu_count() inside a container reports the host's CPUs.
# Linux CPU defaults measured in the container (5 s clip, server path, x20): ONNX int8 age/gender,
# 3 threads per model, oneDNN off, 4 s speech window -> p50 275 ms, p95 310 ms on a loaded host.
ENV OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 TORCH_THREADS=3 QUANTIZE_INT8=true TORCH_MKLDNN=false \
    MODEL_DIR=/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    XDG_CACHE_HOME=/tmp/.cache HOME=/tmp REPORTS_DIR=/app/reports
EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,sys;sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/readyz',timeout=2).status==200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
