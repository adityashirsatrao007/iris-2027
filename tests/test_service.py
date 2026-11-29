"""Contract tests for the HTTP service, with no model runtime installed.

A stub detector stands in for the checkpoint-backed backend, so these tests
pin the parts that matter operationally: status codes, the error envelope,
size and type limits, the timeout path, and the fact that "no model" is a 503
rather than a fabricated prediction.
"""

from __future__ import annotations

import io
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from service.app import ApiError, ServiceSettings, create_app
from service.detectors import ModelNotLoaded, Prediction


def png_bytes(size=(8, 8), color=(120, 30, 30)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


class StubDetector:
    name = "stub"
    loaded = True

    def __init__(self, delay: float = 0.0, scores=None) -> None:
        self.delay = delay
        self.scores = scores or {"original": 0.7, "restored": 0.2, "generated": 0.1}

    def predict(self, image):
        time.sleep(self.delay)
        return Prediction(label=max(self.scores, key=self.scores.__getitem__),
                          scores=self.scores)


class MissingDetector:
    name = "none"
    loaded = False

    def predict(self, image):
        raise ModelNotLoaded("no detector is configured")


def client(detector=None, **overrides) -> TestClient:
    return TestClient(create_app(detector or StubDetector(), ServiceSettings(**overrides)))


def test_health_reports_model_state() -> None:
    body = client().get("/health").json()
    assert body["status"] == "ok"
    assert body["model"] == "stub"
    assert body["model_loaded"] is True
    assert body["limits"]["max_upload_bytes"] > 0


def test_health_without_a_model_is_still_live() -> None:
    body = client(MissingDetector()).get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is False


def test_ready_is_503_without_a_model() -> None:
    assert client(MissingDetector()).get("/ready").status_code == 503


def test_predict_returns_label_scores_and_timing() -> None:
    response = client().post("/predict", content=png_bytes(),
                             headers={"content-type": "image/png"})
    assert response.status_code == 200
    body = response.json()
    assert body["label"] == "original"
    assert body["scores"]["original"] == pytest.approx(0.7)
    assert body["model"] == "stub"
    assert body["elapsed_ms"] >= 0
    assert response.headers["x-request-id"]


def test_request_id_is_echoed_when_supplied() -> None:
    response = client().post("/predict", content=png_bytes(),
                             headers={"content-type": "image/png",
                                      "x-request-id": "trace-123"})
    assert response.headers["x-request-id"] == "trace-123"


def test_oversized_body_is_413() -> None:
    body = png_bytes()
    response = client(max_upload_bytes=len(body) - 1).post(
        "/predict", content=body, headers={"content-type": "image/png"}
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


def test_declared_oversized_body_is_rejected_before_reading() -> None:
    response = client(max_upload_bytes=100).post(
        "/predict", content=png_bytes(),
        headers={"content-type": "image/png", "content-length": "100000"},
    )
    assert response.status_code == 413


def test_wrong_content_type_is_415() -> None:
    response = client().post("/predict", content=b"%PDF-1.4",
                             headers={"content-type": "application/pdf"})
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_media_type"


def test_empty_body_is_422() -> None:
    response = client().post("/predict", content=b"",
                             headers={"content-type": "image/png"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "empty_body"


def test_corrupt_image_is_422_not_a_traceback() -> None:
    response = client().post("/predict", content=b"not an image",
                             headers={"content-type": "image/png"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_image"


def test_missing_model_is_503() -> None:
    response = client(MissingDetector()).post(
        "/predict", content=png_bytes(), headers={"content-type": "image/png"}
    )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_not_loaded"


def test_slow_inference_is_504() -> None:
    response = client(StubDetector(delay=0.3), timeout_seconds=0.01).post(
        "/predict", content=png_bytes(), headers={"content-type": "image/png"}
    )
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "inference_timeout"


def test_default_app_starts_without_a_model() -> None:
    """The module-level ASGI app is what the container serves."""
    from service.app import app as default_app

    with TestClient(default_app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is False
        assert client.get("/ready").status_code == 503
        predict = client.post(
            "/predict", content=png_bytes(), headers={"content-type": "image/png"}
        )
        assert predict.status_code == 503
        assert predict.json()["error"]["code"] == "model_not_loaded"


def test_api_error_envelope_shape() -> None:
    error = ApiError(418, "teapot", "short and stout")
    assert (error.status_code, error.code, error.message) == (418, "teapot", "short and stout")
