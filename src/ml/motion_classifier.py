"""Neural-network motion classifier used when the phone model is unavailable.

The bootstrap examples are synthetic and are suitable for wiring/demo only.
Replace them with consented, labeled sensor windows before relying on the
predictions for user-facing activity tracking.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..localization import message, normalize_locale

MODEL_VERSION = "motion-mlp-synthetic-v1"
FEATURES = (
    "accelerometer_magnitude_mean",
    "accelerometer_magnitude_std",
    "gyroscope_magnitude_mean",
    "gyroscope_magnitude_std",
)
LABELS = ("walking", "running", "cycling", "fitness", "other")


@lru_cache(maxsize=1)
def _model() -> Pipeline:
    """Train a small reproducible MLP for the API fallback classifier."""
    rng = np.random.default_rng(42)
    centers = np.array(
        [
            [9.8, 0.25, 0.3, 0.15],  # walking
            [10.1, 2.1, 1.9, 1.0],  # running
            [9.8, 0.35, 1.6, 0.8],  # cycling
            [10.0, 1.45, 1.2, 1.2],  # fitness
            [9.8, 0.05, 0.08, 0.05],  # still / other
        ]
    )
    scales = np.array([0.3, 0.2, 0.3, 0.2])
    samples_per_class = 500
    features = np.vstack(
        [rng.normal(center, scales, size=(samples_per_class, 4)) for center in centers]
    )
    labels = np.repeat(np.array(LABELS), samples_per_class)
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(32, 16),
                    activation="relu",
                    max_iter=600,
                    random_state=42,
                ),
            ),
        ]
    )
    return model.fit(features, labels)


def classify_motion(
    features: dict[str, float], locale: str = "id"
) -> dict[str, object]:
    resolved_locale = normalize_locale(locale)
    row = np.array([[float(features.get(name, 0.0)) for name in FEATURES]])
    model = _model()
    probabilities = model.predict_proba(row)[0]
    index = int(np.argmax(probabilities))
    activity = str(model.classes_[index])
    confidence = float(probabilities[index])
    return {
        "activity": activity,
        "activityLabel": message(f"motion_{activity}", resolved_locale),
        "locale": resolved_locale,
        "confidence": round(confidence, 4),
        "isUnknown": confidence < 0.45,
        "source": "backend_ml",
        "modelType": "MLPClassifier",
        "modelVersion": MODEL_VERSION,
        "featureVersion": "motion-features-v1",
        "disclaimer": message("screening_only", resolved_locale),
    }
