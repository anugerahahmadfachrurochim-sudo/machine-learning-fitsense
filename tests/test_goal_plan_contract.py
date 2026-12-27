from src.api.schemas.goal_plan import GoalPlanResponse


def test_goal_plan_contract_contains_complete_goal_flow_data() -> None:
    response = GoalPlanResponse.model_validate(
        {
            "goal": "gain_muscle",
            "goalLabel": "Tambah otot",
            "profileComplete": True,
            "title": "Rencana tambah otot",
            "summary": "Latihan kekuatan bertahap.",
            "safetyNotices": ["Berhenti bila nyeri tajam."],
            "steps": [
                {
                    "id": "baseline",
                    "order": 1,
                    "title": "Tetapkan baseline",
                    "description": "Catat kemampuan awal.",
                    "instructions": ["Catat beban awal."],
                    "estimatedMinutes": 10,
                    "route": "/goals/gain-muscle/tutorial",
                    "completed": False,
                }
            ],
            "nutrition": {
                "calorieTarget": 2500,
                "calorieAdjustment": 250,
                "proteinTargetG": 130,
                "waterTargetMl": 2450,
                "guidance": ["Makan protein setiap kali makan."],
            },
            "training": {
                "category": "gym",
                "planIds": ["strength-beginner"],
                "guidance": ["Naikkan beban secara bertahap."],
            },
            "progress": {
                "currentWeightKg": 70.0,
                "targetWeightKg": 73.0,
                "completionPercent": 0.0,
                "weeklyChangeKg": 0.0,
                "completedSteps": 0,
            },
            "confidence": 0.78,
            "modelVersion": "goal-plan-v1",
            "ruleVersion": "fitness-rules-v1",
            "limitations": ["Bukan diagnosis medis."],
        }
    )

    assert response.goal == "gain_muscle"
    assert response.steps[0].order == 1
    assert response.nutrition.protein_target_g == 130
    assert response.training.plan_ids == ["strength-beginner"]
    assert response.progress.completed_steps == 0


def test_goal_plan_contract_rejects_unknown_goal() -> None:
    try:
        GoalPlanResponse.model_validate({"goal": "unknown"})
    except ValueError:
        return
    raise AssertionError("unknown goals must be rejected")
