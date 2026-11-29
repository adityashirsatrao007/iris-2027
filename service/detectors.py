"""Detector backends for the HTTP service.

The service is deliberately split from the evaluation protocol: a detector here
answers one question ("what does this single image look like?") and never
touches the paired benchmarks. The default backend is ``NullDetector`` so the
container starts and reports its state honestly instead of inventing scores
when no checkpoint is mounted.

``ProbeDetector`` reproduces the frozen ResNet-50 + joblib probe from
``scripts/demo_app.py``. Torch is imported lazily so the service, its tests and
the health endpoint work in a slim image with no model runtime installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

__all__ = [
    "LABELS",
    "Detector",
    "ModelNotLoaded",
    "NullDetector",
    "Prediction",
    "ProbeDetector",
    "build_detector",
]

LABELS = ("original", "restored", "generated")


class ModelNotLoaded(RuntimeError):
    """Raised when a prediction is requested without model artifacts."""


@dataclass(frozen=True)
class Prediction:
    label: str
    scores: dict[str, float]
    threshold: float = 0.5

    def as_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "scores": {k: round(v, 6) for k, v in self.scores.items()},
            "threshold": self.threshold,
        }


class Detector(Protocol):
    name: str
    loaded: bool

    def predict(self, image) -> Prediction:  # PIL.Image.Image
        ...


class NullDetector:
    """Starts fine, refuses to guess."""

    name = "none"
    loaded = False

    def predict(self, image) -> Prediction:
        raise ModelNotLoaded(
            "no detector is configured: mount a probe checkpoint and set "
            "IRIS27_DETECTOR=probe (see docs/ARCHITECTURE.md)"
        )


class ProbeDetector:
    """Frozen ImageNet ResNet-50 features + a fitted scikit-learn classifier."""

    name = "probe"
    loaded = True

    def __init__(self, probe_path: str | Path, device: str = "cpu") -> None:
        import joblib
        import torch
        from torchvision import models, transforms

        path = Path(probe_path)
        if not path.is_file():
            raise FileNotFoundError(f"probe checkpoint not found: {path}")

        self._torch = torch
        self._device = torch.device(device)
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        backbone.fc = torch.nn.Identity()
        self._backbone = backbone.eval().to(self._device)
        self._classifier = joblib.load(path)
        self._transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

    def predict(self, image) -> Prediction:
        tensor = self._transform(image.convert("RGB")).unsqueeze(0).to(self._device)
        with self._torch.inference_mode():
            features = self._backbone(tensor).cpu().numpy()
        probabilities = self._classifier.predict_proba(features)[0]
        scores = {
            str(label): float(probability)
            for label, probability in zip(self._classifier.classes_, probabilities)
        }
        label = max(scores, key=scores.__getitem__)
        return Prediction(label=label, scores=scores)


def build_detector(kind: str = "none", probe_path: str | None = None,
                   device: str = "cpu") -> Detector:
    """Construct the configured backend, failing loudly on misconfiguration."""
    if kind == "none":
        return NullDetector()
    if kind == "probe":
        if not probe_path:
            raise ValueError("IRIS27_PROBE_PATH must be set when IRIS27_DETECTOR=probe")
        return ProbeDetector(probe_path, device=device)
    raise ValueError(f"unknown detector {kind!r}; choose from none, probe")
