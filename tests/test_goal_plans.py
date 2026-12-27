from src.domain.goal_plans import SUPPORTED_GOALS, build_goal_plan


def test_all_supported_goals_return_ordered_steps_and_real_targets() -> None:
    payload = {
        "height_cm": 175,
        "body_weight_kg": 70,
        "age_years": 28,
        "sex": "male",
        "activity_kind": "gym",
    }

    for goal in SUPPORTED_GOALS:
        result = build_goal_plan({**payload, "goal": goal}, locale="id")

        assert result["goal"] == goal
        assert result["profileComplete"] is True
        assert result["steps"]
        assert [step["order"] for step in result["steps"]] == list(
            range(1, len(result["steps"]) + 1)
        )
        assert result["nutrition"]["proteinTargetG"] > 0
        assert result["training"]["planIds"]
        assert result["limitations"]
        assert all(len(step["instructions"]) >= 3 for step in result["steps"])
        assert all(step["route"].startswith(f"/goals/{goal}/") for step in result["steps"])


def test_incomplete_profile_is_explicit_and_does_not_fabricate_calorie_target() -> None:
    result = build_goal_plan({"goal": "lose_weight", "body_weight_kg": 70}, locale="en")

    assert result["profileComplete"] is False
    assert result["nutrition"]["calorieTarget"] is None
    assert result["confidence"] < 0.5


def test_recommended_goal_uses_profile_target_before_bmi_fallback() -> None:
    result = build_goal_plan(
        {
            "exercise_target": "gain_muscle",
            "height_cm": 190,
            "body_weight_kg": 60,
        },
        locale="en",
    )

    assert result["goal"] == "gain_muscle"
