from src.ml.motion_classifier import classify_motion


def test_motion_classifier_returns_a_versioned_prediction():
    result = classify_motion(
        {
            "accelerometer_magnitude_mean": 9.8,
            "accelerometer_magnitude_std": 0.2,
            "gyroscope_magnitude_mean": 0.3,
            "gyroscope_magnitude_std": 0.1,
        }
    )

    assert result["activity"] == "walking"
    assert result["activityLabel"] == "Jalan kaki"
    assert result["locale"] == "id"
    assert result["modelVersion"] == "motion-mlp-synthetic-v1"
    assert result["source"] == "backend_ml"
    assert result["modelType"] == "MLPClassifier"


def test_motion_classifier_localizes_english_label():
    result = classify_motion(
        {
            "accelerometer_magnitude_mean": 10.0,
            "accelerometer_magnitude_std": 2.0,
            "gyroscope_magnitude_mean": 1.1,
            "gyroscope_magnitude_std": 0.8,
        },
        locale="en",
    )

    assert result["activity"] == "running"
    assert result["activityLabel"] == "Running"
    assert result["locale"] == "en"
