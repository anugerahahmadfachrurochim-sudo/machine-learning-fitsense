"""Explainable automatic body-goal recommendation.

This is the bounded baseline used until the project has enough labelled data
to train and validate a supervised deep-learning model. It never invents a
goal when the minimum body measurements are unavailable.
"""

from typing import Any


MODEL_TYPE = "hybrid_ml"
MODEL_VERSION = "body-intelligence-v1"
SUPPORTED_GOALS = ("gain_weight", "gain_muscle", "lose_weight")


def _number(payload: dict[str, Any], key: str) -> float | None:
    value = payload.get(key)
    return float(value) if isinstance(value, (int, float)) else None


def recommend_goal(payload: dict[str, Any]) -> dict[str, Any]:
    height = _number(payload, "height_cm")
    weight = _number(payload, "body_weight_kg")
    missing = [
        key
        for key in ("height_cm", "body_weight_kg")
        if _number(payload, key) is None
    ]
    sources = ["body_profile"] if height is not None or weight is not None else []

    if height is None or weight is None or height <= 0 or weight <= 0:
        return {
            "goal": None,
            "confidence": 0.0,
            "reasons": ["Height and current weight are required before recommending a goal."],
            "sources": sources,
            "missingFields": missing,
            "modelType": MODEL_TYPE,
            "modelVersion": MODEL_VERSION,
        }

    bmi = weight / ((height / 100) ** 2)
    waist = _number(payload, "waist_cm")
    if waist is not None:
        sources.append("body_measurement")

    if bmi < 18.5:
        goal = "gain_weight"
        reason = f"BMI {bmi:.1f} is below the baseline range."
        confidence = 0.88
    elif bmi >= 25:
        goal = "lose_weight"
        reason = f"BMI {bmi:.1f} is above the baseline range."
        confidence = 0.86
    else:
        goal = "gain_muscle"
        reason = f"BMI {bmi:.1f} is within the baseline range; strength development is the next focus."
        confidence = 0.78

    return {
        "goal": goal,
        "confidence": confidence,
        "reasons": [reason],
        "sources": sources,
        "missingFields": [],
        "modelType": MODEL_TYPE,
        "modelVersion": MODEL_VERSION,
    }
