from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from ...domain.wellness_analysis import analyze_mindfulness, analyze_sleep
from ...ml.wellness_models import (
    predict_activity_performance,
    predict_hydration_nutrition,
)
from ..dependencies import require_api_key

router = APIRouter(tags=["wellness"], dependencies=[Depends(require_api_key)])


@router.post("/sleep/analyze")
def sleep_analyze(payload: dict[str, Any]) -> dict[str, Any]:
    """Analyze recent sleep sessions (Sleep Cycle module)."""
    try:
        return analyze_sleep(payload)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post("/mindfulness/analyze")
def mindfulness_analyze(payload: dict[str, Any]) -> dict[str, Any]:
    """Analyze recent breathing/meditation sessions (Calm module)."""
    try:
        return analyze_mindfulness(payload)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post("/nutrition/analyze")
def nutrition_analyze(payload: dict[str, Any]) -> dict[str, Any]:
    """Predict personalized hydration & nutrition targets (MyFitnessPal module)."""
    return predict_hydration_nutrition(payload)


@router.post("/activity/analyze")
def activity_analyze(payload: dict[str, Any]) -> dict[str, Any]:
    """Predict training load & recovery tier (Strava module)."""
    return predict_activity_performance(payload)
