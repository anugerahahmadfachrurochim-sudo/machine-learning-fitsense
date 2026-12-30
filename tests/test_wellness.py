from src.domain.wellness_analysis import analyze_mindfulness, analyze_sleep
from src.ml.wellness_models import (
    predict_activity_performance,
    predict_hydration_nutrition,
)


def test_analyze_sleep_returns_metrics_and_recommendations():
    result = analyze_sleep(
        {
            "locale": "en",
            "sessions": [
                {"durationMinutes": 480, "qualityScore": 92},
                {"durationMinutes": 470, "qualityScore": 88},
            ],
        }
    )
    assert result["status"] == "ok"
    assert "MLPRegressor" in result["modelType"]
    assert result["averageDurationMinutes"] == 475
    assert result["averageQualityScore"] == 90
    assert result["predictedNextQualityScore"] >= 60
    assert result["consistencyScore"] >= 90
    assert result["recommendedSmartWakeWindowMinutes"] == 20
    assert "medical diagnosis" in result["disclaimer"]


def test_analyze_sleep_handles_empty_sessions():
    result = analyze_sleep({"locale": "id", "sessions": []})
    assert result["status"] == "insufficient_data"
    assert "bukan diagnosis medis" in result["disclaimer"]


def test_analyze_mindfulness_computes_stress_delta_and_pattern():
    result = analyze_mindfulness(
        {
            "locale": "id",
            "sessions": [
                {"durationSeconds": 180, "stressBefore": 8, "stressAfter": 7},
            ],
        }
    )
    assert result["status"] == "ok"
    assert result["modelType"] == "MLPClassifier"
    assert result["averageStressReduction"] == 1.0
    assert result["recommendedPattern"] == "breathing_478"
    assert "bukan diagnosis medis" in result["disclaimer"]


def test_predict_hydration_nutrition_uses_ml_and_dl_models():
    result = predict_hydration_nutrition(
        {
            "locale": "id",
            "weightKg": 70,
            "activeMinutes": 45,
            "caloriesBurned": 350,
            "currentWaterMl": 400,
            "currentCalories": 600,
        }
    )
    assert result["status"] == "ok"
    assert result["modelType"] == "MLPRegressor+GradientBoosting"
    assert 1500 <= result["dailyWaterTargetMl"] <= 5000
    assert 1300 <= result["dailyCalorieTarget"] <= 4200
    assert len(result["recommendedServingSizesMl"]) == 2
    assert result["recommendedServingSizesMl"][0] < result["recommendedServingSizesMl"][1]
    assert "kalori" in result["summary"]


def test_predict_activity_performance_uses_ml_and_dl_models():
    result = predict_activity_performance(
        {
            "locale": "en",
            "totalMinutes": 180,
            "totalCalories": 1400,
            "averageHeartRate": 145,
            "sessionsCount": 5,
        }
    )
    assert result["status"] == "ok"
    assert result["modelType"] == "MLPRegressor+RandomForest"
    assert result["trainingLoadScore"] > 0
    assert result["performanceTier"] in ("recovery", "aerobic_base", "tempo", "peak")
    assert result["recommendedRecoveryHours"] in (12, 24, 36)
