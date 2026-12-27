from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


GoalKey = Literal["gain_weight", "gain_muscle", "lose_weight"]


class GoalStep(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: str
    order: int = Field(ge=1)
    title: str
    description: str
    instructions: list[str]
    estimated_minutes: int = Field(alias="estimatedMinutes", ge=0)
    route: str
    completed: bool = False


class GoalNutrition(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    calorie_target: int | None = Field(alias="calorieTarget", default=None, ge=0)
    calorie_adjustment: int | None = Field(
        alias="calorieAdjustment", default=None
    )
    protein_target_g: int | None = Field(alias="proteinTargetG", default=None, ge=0)
    water_target_ml: int | None = Field(alias="waterTargetMl", default=None, ge=0)
    guidance: list[str] = Field(default_factory=list)


class GoalTraining(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    category: str
    plan_ids: list[str] = Field(alias="planIds", default_factory=list)
    guidance: list[str] = Field(default_factory=list)


class GoalProgress(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    current_weight_kg: float | None = Field(alias="currentWeightKg", default=None)
    target_weight_kg: float | None = Field(alias="targetWeightKg", default=None)
    completion_percent: float = Field(alias="completionPercent", ge=0, le=100)
    weekly_change_kg: float = Field(alias="weeklyChangeKg")
    completed_steps: int = Field(alias="completedSteps", ge=0)


class GoalPlanResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    goal: GoalKey
    goal_label: str = Field(alias="goalLabel")
    profile_complete: bool = Field(alias="profileComplete")
    title: str
    summary: str
    safety_notices: list[str] = Field(alias="safetyNotices", default_factory=list)
    steps: list[GoalStep]
    nutrition: GoalNutrition
    training: GoalTraining
    progress: GoalProgress
    confidence: float = Field(ge=0, le=1)
    model_version: str = Field(alias="modelVersion")
    rule_version: str = Field(alias="ruleVersion")
    limitations: list[str] = Field(default_factory=list)
