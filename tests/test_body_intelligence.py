from src.domain.body_intelligence import recommend_goal


def test_recommends_weight_gain_from_complete_underweight_profile():
    result = recommend_goal(
        {
            "height_cm": 170,
            "body_weight_kg": 48,
            "waist_cm": 68,
            "fitness_level": "beginner",
            "exercise_target": None,
        }
    )

    assert result["goal"] == "gain_weight"
    assert result["confidence"] > 0.7
    assert "body_profile" in result["sources"]
    assert result["modelType"] == "hybrid_ml"


def test_recommends_muscle_gain_for_normal_bmi_without_explicit_goal():
    result = recommend_goal(
        {
            "height_cm": 170,
            "body_weight_kg": 65,
            "waist_cm": 78,
            "fitness_level": "intermediate",
        }
    )

    assert result["goal"] == "gain_muscle"
    assert result["missingFields"] == []


def test_refuses_to_guess_when_required_body_data_is_missing():
    result = recommend_goal({"height_cm": 170})

    assert result["goal"] is None
    assert "body_weight_kg" in result["missingFields"]
    assert result["confidence"] == 0
