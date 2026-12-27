from typing import Any

from fastapi import APIRouter, Depends, Query

from ..dependencies import require_api_key
from ...domain.goal_plans import build_goal_plan

router = APIRouter(tags=["goal-plans"], dependencies=[Depends(require_api_key)])


@router.post("/goal-plan")
def goal_plan(
    observation: dict[str, Any],
    locale: str = Query(default="en", pattern="^(id|en)$"),
) -> dict[str, Any]:
    return build_goal_plan(observation, locale=locale)
