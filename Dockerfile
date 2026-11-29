# Slim image for the inference service. The default detector is "none", so this
# builds and starts with no model artifacts. To serve the probe, build with
#   docker build --build-arg INSTALL_TORCH=true -t iris27-service .
# and mount a joblib checkpoint, then set IRIS27_DETECTOR=probe and
# IRIS27_PROBE_PATH=/models/probe.joblib.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements-service.txt ./
RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements-service.txt

# CPU-only torch, only when the probe backend is actually needed.
ARG INSTALL_TORCH=false
RUN if [ "$INSTALL_TORCH" = "true" ]; then \
        python -m pip install --index-url https://download.pytorch.org/whl/cpu \
            torch torchvision; \
    fi

COPY service ./service

RUN useradd --create-home --uid 10001 appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
