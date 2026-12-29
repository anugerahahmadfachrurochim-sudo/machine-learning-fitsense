"""Small deterministic fallback classifier for motion windows."""

from ..localization import message, normalize_locale

MODEL_VERSION = "motion-baseline-v1"


def classify_motion(
    features: dict[str, float], locale: str = "id"
) -> dict[str, object]:
    resolved_locale = normalize_locale(locale)
    deviation = float(features.get("accelerometer_magnitude_std", 0.0))
    activity = "walking" if deviation < 1.5 else "running"
    confidence = max(0.1, min(0.95, 1 - deviation / 4))
    label_key = f"motion_{activity}"
    return {
        "activity": activity,
        "activityLabel": message(label_key, resolved_locale),
        "locale": resolved_locale,
        "confidence": confidence,
        "isUnknown": False,
        "source": "backend_fallback",
        "modelVersion": MODEL_VERSION,
        "featureVersion": "motion-features-v1",
        "disclaimer": message("screening_only", resolved_locale),
    }
