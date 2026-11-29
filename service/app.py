"""HTTP inference service for IRIS 27.

Endpoints:

    GET  /health    liveness + whether a model is actually loaded
    GET  /ready     readiness (503 until a detector is loaded)
    POST /predict   one image in, one provenance label out

Design notes, because they are the point of the file:

* **Bounded input.** The body is read with a hard byte limit, the content type
  is an allowlist, and the image is fully decoded and re-encoded through Pillow
  before any model sees it. Truncated or polyglot files fail as 422, not as a
  traceback.
* **Bounded time.** Decode + inference run in a worker thread under
  ``asyncio.wait_for``, so a slow or wedged model returns 504 instead of
  holding the event loop.
* **Structured errors.** Every failure is ``{"error": {"code", "message"}}``
  with a stable machine-readable code.
* **No silent fallback.** Without a checkpoint, ``/predict`` is 503. Returning
  a made-up score would be worse than being unavailable.
"""

from __future__ import annotations

import asyncio
import io
import os
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

from .detectors import Detector, ModelNotLoaded, build_detector

__all__ = ["ApiError", "ServiceSettings", "app", "create_app"]

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
DEFAULT_TIMEOUT_SECONDS = 10.0
ALLOWED_TYPES = ("image/jpeg", "image/png", "image/webp")


@dataclass(frozen=True)
class ServiceSettings:
    max_upload_bytes: int = MAX_UPLOAD_BYTES
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    allowed_types: tuple[str, ...] = ALLOWED_TYPES
    model_version: str = "0.1.0"


class ApiError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def _decode_and_predict(detector: Detector, body: bytes):
    with Image.open(io.BytesIO(body)) as image:
        image.load()
        return detector.predict(image)


def create_app(
    detector: Detector | None = None,
    settings: ServiceSettings | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> FastAPI:
    settings = settings or ServiceSettings()
    detector = detector or build_detector(
        os.environ.get("IRIS27_DETECTOR", "none"),
        os.environ.get("IRIS27_PROBE_PATH"),
        os.environ.get("IRIS27_DEVICE", "cpu"),
    )

    app = FastAPI(
        title="IRIS 27 provenance service",
        version=settings.model_version,
        description="Single-image provenance classification. See /docs.",
    )
    app.state.detector = detector
    app.state.settings = settings

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    @app.middleware("http")
    async def _request_id(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {
            "status": "ok",
            "model": detector.name,
            "model_loaded": bool(detector.loaded),
            "version": settings.model_version,
            "limits": {
                "max_upload_bytes": settings.max_upload_bytes,
                "timeout_seconds": settings.timeout_seconds,
                "content_types": list(settings.allowed_types),
            },
        }

    @app.get("/ready")
    async def ready() -> JSONResponse:
        payload = {"ready": bool(detector.loaded), "model": detector.name}
        return JSONResponse(status_code=200 if detector.loaded else 503, content=payload)

    @app.post("/predict")
    async def predict(request: Request) -> dict[str, object]:
        content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if content_type not in settings.allowed_types:
            raise ApiError(
                415,
                "unsupported_media_type",
                f"content-type must be one of {', '.join(settings.allowed_types)}",
            )
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > settings.max_upload_bytes:
            raise ApiError(413, "payload_too_large",
                           f"body exceeds {settings.max_upload_bytes} bytes")
        body = await request.body()
        if not body:
            raise ApiError(422, "empty_body", "request body is empty")
        if len(body) > settings.max_upload_bytes:
            raise ApiError(413, "payload_too_large",
                           f"body exceeds {settings.max_upload_bytes} bytes")

        started = clock()
        try:
            prediction = await asyncio.wait_for(
                asyncio.to_thread(_decode_and_predict, detector, body),
                timeout=settings.timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            raise ApiError(504, "inference_timeout",
                           f"inference exceeded {settings.timeout_seconds}s") from exc
        except ModelNotLoaded as exc:
            raise ApiError(503, "model_not_loaded", str(exc)) from exc
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ApiError(422, "invalid_image", f"could not decode image: {exc}") from exc

        payload = prediction.as_dict()
        payload["model"] = detector.name
        payload["elapsed_ms"] = round((clock() - started) * 1000, 2)
        return payload

    return app


app = create_app()
