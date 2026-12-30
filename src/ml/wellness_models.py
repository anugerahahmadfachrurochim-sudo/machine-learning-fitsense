"""Machine Learning & Deep Learning models for FitSense wellness & sports modules.

Covers:
- MyFitnessPal (Nutrition & Hydration): MLPRegressor (Deep Learning) + GradientBoostingRegressor
- Sleep Cycle: MLPRegressor (Deep Learning) sleep quality & smart-wake estimator
- Calm (Mindfulness): MLPClassifier (Deep Learning) breathing cadence recommender
- Strava (Activity & Sports): MLPRegressor + RandomForestClassifier training-load & recovery analyzer
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _make_hydration_dataset(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = 480
    weight_kg = rng.uniform(42.0, 115.0, n)
    active_min = rng.uniform(0.0, 180.0, n)
    calories_burned = rng.uniform(0.0, 1400.0, n)
    # Physiology-grounded hydration target (33 mL/kg + 10 mL per active min + sweat adjustment)
    water_target = (
        weight_kg * 33.0 + active_min * 9.5 + calories_burned * 0.45 + rng.normal(0, 45, n)
    ).clip(1500.0, 5000.0)
    # Personalized daily calorie reference (BMR proxy + activity expenditure)
    calorie_target = (
        1150.0 + weight_kg * 13.5 + active_min * 5.2 + calories_burned * 0.65 + rng.normal(0, 55, n)
    ).clip(1300.0, 4200.0)
    x = np.column_stack([weight_kg, active_min, calories_burned])
    return x, water_target, calorie_target


def _make_sleep_dataset(seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = 400
    avg_dur = rng.uniform(240.0, 620.0, n)
    std_dur = rng.uniform(5.0, 140.0, n)
    awakenings = rng.uniform(0.0, 6.0, n)
    active_min = rng.uniform(0.0, 120.0, n)
    dur_score = np.where(
        (avg_dur >= 420.0) & (avg_dur <= 540.0),
        100.0,
        np.where(avg_dur < 420.0, np.maximum(25.0, (avg_dur / 420.0) * 100.0), 86.0),
    )
    quality = (
        dur_score - awakenings * 6.5 - (std_dur / 120.0) * 12.0 + np.minimum(active_min, 60.0) * 0.05
    ).clip(20.0, 100.0)
    x = np.column_stack([avg_dur, std_dur, awakenings, active_min])
    return x, quality


def _make_mindfulness_dataset(seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = 420
    stress_after = rng.uniform(1.0, 10.0, n)
    total_min = rng.uniform(1.0, 60.0, n)
    avg_dur_sec = rng.uniform(60.0, 900.0, n)
    labels: list[str] = []
    for s, tm in zip(stress_after, total_min):
        if s >= 6.5:
            labels.append("breathing_478")
        elif tm < 6.0:
            labels.append("breathing_box")
        else:
            labels.append("breathing_coherent")
    x = np.column_stack([stress_after, total_min, avg_dur_sec])
    return x, np.array(labels)


def _make_activity_dataset(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = 450
    total_min = rng.uniform(0.0, 420.0, n)
    total_kcal = rng.uniform(0.0, 3500.0, n)
    avg_hr = rng.uniform(60.0, 175.0, n)
    sessions = rng.uniform(0.0, 14.0, n)
    load = (
        total_min * 0.45 + total_kcal * 0.03 + np.maximum(0.0, avg_hr - 60.0) * 0.65 + sessions * 4.0
    ).clip(0.0, 300.0)
    tiers: list[str] = []
    for l_val, s_val in zip(load, sessions):
        if s_val < 1 or l_val < 35:
            tiers.append("recovery")
        elif l_val < 110:
            tiers.append("aerobic_base")
        elif l_val < 190:
            tiers.append("tempo")
        else:
            tiers.append("peak")
    x = np.column_stack([total_min, total_kcal, avg_hr, sessions])
    return x, load, np.array(tiers)


@lru_cache(maxsize=1)
def _hydration_nutrition_models() -> tuple[Pipeline, Pipeline]:
    x, y_water, y_cal = _make_hydration_dataset()
    water_dl = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", max_iter=300, random_state=42)),
    ])
    water_dl.fit(x, y_water)

    cal_gb = Pipeline([
        ("scaler", StandardScaler()),
        ("gb", GradientBoostingRegressor(n_estimators=120, max_depth=3, random_state=42)),
    ])
    cal_gb.fit(x, y_cal)
    return water_dl, cal_gb


@lru_cache(maxsize=1)
def _sleep_dl_model() -> Pipeline:
    x, y = _make_sleep_dataset()
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", max_iter=300, random_state=42)),
    ])
    model.fit(x, y)
    return model


@lru_cache(maxsize=1)
def _mindfulness_dl_model() -> Pipeline:
    x, y = _make_mindfulness_dataset()
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", max_iter=350, random_state=42)),
    ])
    model.fit(x, y)
    return model


@lru_cache(maxsize=1)
def _activity_models() -> tuple[Pipeline, Pipeline]:
    x, y_load, y_tier = _make_activity_dataset()
    load_dl = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", max_iter=300, random_state=42)),
    ])
    load_dl.fit(x, y_load)

    tier_rf = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    tier_rf.fit(x, y_tier)
    return load_dl, tier_rf


def _disclaimer(locale: str) -> str:
    if locale.startswith("en"):
        return "AI/ML educational wellness guidance only, not a medical diagnosis."
    return "Panduan kebugaran edukatif berbasis AI/ML, bukan diagnosis medis."


def predict_hydration_nutrition(payload: dict[str, Any]) -> dict[str, Any]:
    """Predict personalized daily hydration & calorie targets + smart serving sizes."""
    locale = str(payload.get("locale") or "id").lower()
    is_en = locale.startswith("en")
    weight_kg = float(payload.get("weightKg") or 65.0)
    weight_kg = max(30.0, min(200.0, weight_kg))
    active_min = max(0.0, min(300.0, float(payload.get("activeMinutes") or 0.0)))
    burned_kcal = max(0.0, min(3000.0, float(payload.get("caloriesBurned") or 0.0)))
    current_water = max(0.0, float(payload.get("currentWaterMl") or 0.0))
    current_cal = max(0.0, float(payload.get("currentCalories") or 0.0))

    water_dl, cal_gb = _hydration_nutrition_models()
    features = np.array([[weight_kg, active_min, burned_kcal]], dtype=float)
    water_target = int(round(float(water_dl.predict(features)[0]) / 10.0) * 10)
    water_target = max(1500, min(5000, water_target))
    cal_target = int(round(float(cal_gb.predict(features)[0]) / 10.0) * 10)
    cal_target = max(1300, min(4200, cal_target))

    remaining_water = max(0, water_target - int(round(current_water)))
    remaining_cal = max(0, cal_target - int(round(current_cal)))

    # Dynamic AI-recommended serving sizes based on remaining deficit & body weight (never fixed 250/500)
    if remaining_water > 0:
        primary_sip = int(round(max(120, min(350, remaining_water / 8.0)) / 10.0) * 10)
        secondary_sip = int(round(max(primary_sip + 80, min(650, remaining_water / 4.0)) / 10.0) * 10)
    else:
        primary_sip = int(round((weight_kg * 3.0) / 10.0) * 10)
        secondary_sip = int(round((weight_kg * 6.0) / 10.0) * 10)

    summary = (
        f"AI target: {water_target} ml water ({remaining_water} ml left) & {cal_target} calories/day."
        if is_en
        else f"Target AI: {water_target} ml air (sisa {remaining_water} ml) & {cal_target} kalori/hari."
    )
    return {
        "status": "ok",
        "modelType": "MLPRegressor+GradientBoosting",
        "dailyWaterTargetMl": water_target,
        "remainingWaterMl": remaining_water,
        "recommendedServingSizesMl": [primary_sip, secondary_sip],
        "dailyCalorieTarget": cal_target,
        "remainingCalories": remaining_cal,
        "summary": summary,
        "disclaimer": _disclaimer(locale),
    }


def predict_sleep_quality(avg_duration_min: float, std_dev_min: float, awakenings: float, active_min: float) -> int:
    model = _sleep_dl_model()
    pred = float(model.predict(np.array([[avg_duration_min, std_dev_min, awakenings, active_min]], dtype=float))[0])
    return max(20, min(100, round(pred)))


def predict_mindfulness_pattern(stress_after: float, total_minutes: float, avg_duration_sec: float) -> str:
    model = _mindfulness_dl_model()
    return str(model.predict(np.array([[stress_after, total_minutes, avg_duration_sec]], dtype=float))[0])


def predict_activity_performance(payload: dict[str, Any]) -> dict[str, Any]:
    """Predict training load, performance tier, and recovery hours for Strava activity module."""
    locale = str(payload.get("locale") or "id").lower()
    is_en = locale.startswith("en")
    total_min = max(0.0, float(payload.get("totalMinutes") or 0.0))
    total_cal = max(0.0, float(payload.get("totalCalories") or 0.0))
    avg_hr = float(payload.get("averageHeartRate") or 75.0)
    sessions = max(0.0, float(payload.get("sessionsCount") or 0.0))

    load_dl, tier_rf = _activity_models()
    features = np.array([[total_min, total_cal, avg_hr, sessions]], dtype=float)
    load_score = max(0, min(300, round(float(load_dl.predict(features)[0]))))
    tier = str(tier_rf.predict(features)[0])
    recovery_hours = 12 if load_score < 60 else (24 if load_score < 140 else 36)

    tier_labels_id = {
        "recovery": "Pemulihan Ringan",
        "aerobic_base": "Basis Aerobik",
        "tempo": "Tempo & Daya Tahan",
        "peak": "Performa Puncak",
    }
    tier_labels_en = {
        "recovery": "Active Recovery",
        "aerobic_base": "Aerobic Base",
        "tempo": "Tempo & Endurance",
        "peak": "Peak Training Load",
    }
    tier_label = (tier_labels_en if is_en else tier_labels_id).get(tier, tier)
    summary = (
        f"Training load {load_score}/300 ({tier_label}). Suggested recovery: {recovery_hours}h."
        if is_en
        else f"Beban latihan {load_score}/300 ({tier_label}). Saran pemulihan: {recovery_hours} jam."
    )
    return {
        "status": "ok" if sessions > 0 else "insufficient_data",
        "modelType": "MLPRegressor+RandomForest",
        "trainingLoadScore": load_score,
        "performanceTier": tier,
        "performanceTierLabel": tier_label,
        "recommendedRecoveryHours": recovery_hours,
        "summary": summary,
        "disclaimer": _disclaimer(locale),
    }
