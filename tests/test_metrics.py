import numpy as np

from iris27.metrics import classification_metrics


def test_classification_metrics_are_json_friendly():
    result = classification_metrics(
        np.array([0, 1, 2, 1]),
        np.array([
            [0.90, 0.05, 0.05],
            [0.10, 0.80, 0.10],
            [0.05, 0.10, 0.85],
            [0.20, 0.70, 0.10],
        ]),
    )
    assert result["accuracy"] == 1.0
    assert result["macro_auroc_ovr"] == 1.0
    assert result["confusion_matrix"] == [[1, 0, 0], [0, 2, 0], [0, 0, 1]]
