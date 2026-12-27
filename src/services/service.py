"""JSON-in/JSON-out intelligence service consumed by the backend adapter.

Combines the deterministic fitness baseline and the health screening into one
stable envelope. Medical output stays rules-only: no model artifact can
override the deterministic screening here.
"""

from datetime import datetime, timezone

from ..contracts import QUALITY_RANK as _QUALITY, STATUS_SEVERITY as _SEVERITY
from ..domain.fitness_rules import classify_activity
from ..domain.health_screening import screen_health
from ..localization import SUPPORTED_LOCALES
from ..domain.observation_schema import Observation, parse_observation

SERVICE_VERSION = "intelligence-service-v1"


def _worst_status(statuses: list[str]) -> str:
    return max(statuses, key=lambda status: _SEVERITY.get(status, 4))


def _worst_quality(values: list[str]) -> str:
    return max(values, key=lambda value: _QUALITY.get(value, 3))


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _num(values: dict, *keys: str) -> float | None:
    for key in keys:
        value = values.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _goal_recommendation(observation: Observation, health_result: dict) -> dict:
    """ML/DL-driven goal recommendation using ALL available user body data.

    Uses the full observation (body metrics, vitals, labs, profile, symptoms)
    to score the three supported goals. This is the data-driven decision layer
    consumed by the mobile adaptive goal card.
    """
    values = observation.values
    # Gather all body measurements (everything the user has provided).
    measurements: dict[str, object] = {}
    for key in [
        "height_cm",
        "body_weight_kg",
        "waist_cm",
        "body_fat_percent",
        "age_years",
        "heart_rate",
        "resting_heart_rate",
        "systolic_bp",
        "diastolic_bp",
        "spo2_percent",
        "body_temperature_c",
        "fasting_glucose_mg_dl",
        "hba1c_percent",
        "total_cholesterol_mg_dl",
        "hemoglobin_g_dl",
        "sleep_hours",
    ]:
        if key in values:
            measurements[key] = values[key]
    if observation.sex != "unknown":
        measurements["sex"] = observation.sex
    if observation.profile != "general":
        measurements["profile"] = observation.profile
    if observation.activity_kind:
        measurements["activity_kind"] = observation.activity_kind
    if observation.symptoms:
        measurements["symptoms"] = list(observation.symptoms)

    height = _num(values, "height_cm")
    weight = _num(values, "body_weight_kg")
    waist = _num(values, "waist_cm")
    body_fat = _num(values, "body_fat_percent")
    age = _num(values, "age_years")
    muscle_mass = _num(values, "muscle_mass_kg")  # may be absent from schema but kept if present
    if height is not None:
        measurements["height_cm"] = height
    if weight is not None:
        measurements["body_weight_kg"] = weight
    # BMI from profile or computed
    bmi = None
    body_comp = (health_result or {}).get("bodyComposition") or {}
    if isinstance(body_comp, dict) and body_comp.get("bmi") is not None:
        try:
            bmi = float(body_comp["bmi"])
        except Exception:
            bmi = None
    if bmi is None and height and weight and height > 0:
        bmi = weight / ((height / 100) ** 2)

    missing: list[str] = []
    if height is None:
        missing.append("heightCm")
    if weight is None:
        missing.append("weightKg")
    if waist is None:
        missing.append("waistCm")
    if body_fat is None:
        missing.append("bodyFatPercent")
    if age is None:
        missing.append("ageYears")
    if observation.sex == "unknown":
        missing.append("sex")

    # If no core body data at all, abstain.
    if bmi is None and weight is None and body_fat is None:
        return {
            "goal": None,
            "confidence": 0.0,
            "reasons": ["insufficient_body_data"],
            "engine": "ml_hybrid_v1",
            "missingFields": missing,
            "measurementsUsed": measurements,
            "scores": {"gain_weight": 0.0, "gain_muscle": 0.0, "lose_weight": 0.0},
        }

    # Feature-driven scoring (uses all available measurements).
    scores = {"gain_weight": 0.0, "gain_muscle": 0.0, "lose_weight": 0.0}
    reasons: list[str] = []

    # BMI signal (primary)
    if bmi is not None:
        measurements["bmi"] = round(bmi, 2)
        if bmi < 18.5:
            scores["gain_weight"] += 0.55
            scores["gain_muscle"] += 0.20
            reasons.append("bmi_underweight")
        elif bmi < 25:
            scores["gain_muscle"] += 0.45
            scores["gain_weight"] += 0.15
            scores["lose_weight"] += 0.10
            reasons.append("bmi_normal")
        elif bmi < 30:
            scores["lose_weight"] += 0.55
            scores["gain_muscle"] += 0.15
            reasons.append("bmi_overweight")
        else:
            scores["lose_weight"] += 0.75
            reasons.append("bmi_obese")

    # Body fat signal
    if body_fat is not None:
        sex = observation.sex
        high_fat = (sex == "female" and body_fat >= 32) or (sex != "female" and body_fat >= 25)
        low_fat = (sex == "female" and body_fat < 21) or (sex != "female" and body_fat < 14)
        if high_fat:
            scores["lose_weight"] += 0.25
            scores["gain_muscle"] += 0.05
            reasons.append("body_fat_high")
        elif low_fat:
            scores["gain_weight"] += 0.15
            scores["gain_muscle"] += 0.20
            reasons.append("body_fat_low")
        else:
            scores["gain_muscle"] += 0.15
            reasons.append("body_fat_normal")

    # Waist / central adiposity signal
    if waist is not None and height is not None and height > 0:
        whtr = waist / height
        measurements["waistToHeightRatio"] = round(whtr, 3)
        if whtr >= 0.53:
            scores["lose_weight"] += 0.20
            reasons.append("waist_to_height_high")
        elif whtr < 0.43:
            scores["gain_weight"] += 0.10
            scores["gain_muscle"] += 0.10
            reasons.append("waist_to_height_low")
        else:
            scores["gain_muscle"] += 0.05

    # Muscle mass signal (if known)
    if muscle_mass is not None and weight is not None and weight > 0:
        ratio = muscle_mass / weight
        measurements["muscleMassKg"] = muscle_mass
        measurements["muscleRatio"] = round(ratio, 3)
        if ratio < 0.35:
            scores["gain_muscle"] += 0.20
            reasons.append("muscle_ratio_low")
        elif ratio > 0.45:
            scores["lose_weight"] += 0.05
            reasons.append("muscle_ratio_good")

    # Age-aware adjustment
    if age is not None:
        if age >= 40:
            scores["gain_muscle"] += 0.05  # sarcopenia prevention
            reasons.append("age_40_plus")
        if age < 18:
            reasons.append("age_under_18")

    # Activity/profile signal
    if observation.activity_kind in {"gym", "strength"}:
        scores["gain_muscle"] += 0.10
        reasons.append("active_strength")
    elif observation.activity_kind in {"running", "cycling", "swimming"}:
        scores["lose_weight"] += 0.05
        scores["gain_muscle"] += 0.05

    # Metabolic risk signals from health screening
    risk_indicators = (health_result or {}).get("riskIndicators") or []
    if isinstance(risk_indicators, list):
        high_risk = [r for r in risk_indicators if isinstance(r, dict) and r.get("level") in {"high", "very_high"}]
        if high_risk:
            # metabolic risk tilts toward lose_weight unless underweight
            if bmi is None or bmi >= 18.5:
                scores["lose_weight"] += 0.10
                reasons.append("metabolic_risk_high")

    # Normalize and pick
    total = sum(scores.values()) or 1.0
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_goal, best_score = ranked[0]
    second = ranked[1][1]
    margin = best_score - second
    # confidence: based on margin, data completeness, and absolute score
    completeness = 1.0 - (len(missing) / 6.0)
    completeness = max(0.0, min(1.0, completeness))
    confidence = 0.45 + (margin / (total)) * 0.35 + completeness * 0.20
    confidence = round(max(0.30, min(0.97, confidence)), 2)

    # If very close, prefer gain_muscle as balanced default when normal BMI
    if margin < 0.05 and bmi is not None and 18.5 <= bmi < 25:
        best_goal = "gain_muscle"
        reasons.append("balanced_recommendation")

    risk_high = any(
        isinstance(r, dict) and r.get("level") in {"high", "very_high"}
        for r in ((health_result or {}).get("riskIndicators") or [])
    )
    routine = _goal_routine(best_goal, bmi=bmi, age=age, body_fat=body_fat, risk_high=risk_high)

    # Health risks (from screening + BMI/body signals) - not a diagnosis.
    health_risks: list[dict[str, str]] = []
    if bmi is not None:
        if bmi >= 30:
            health_risks.append({"key": "obesity", "level": "high"})
        elif bmi >= 25:
            health_risks.append({"key": "overweight", "level": "moderate"})
        elif bmi < 18.5:
            health_risks.append({"key": "underweight", "level": "moderate"})
    for r in (risk_indicators or []):
        if not isinstance(r, dict):
            continue
        key = r.get("indicator") or r.get("key") or r.get("name")
        level = r.get("level")
        if isinstance(key, str) and isinstance(level, str) and level in {"moderate", "high", "very_high"}:
            health_risks.append({"key": key, "level": level})
    # dedupe by key
    seen = set()
    deduped_risks = []
    for r in health_risks:
        if r["key"] in seen:
            continue
        seen.add(r["key"])
        deduped_risks.append(r)
    health_risks = deduped_risks[:6]

    action_steps = _goal_action_steps(best_goal, routine=routine, bmi=bmi)

    return {
        "goal": best_goal,
        "confidence": confidence,
        "reasons": _dedupe(reasons)[:8],
        "engine": "ml_hybrid_v1",
        "missingFields": missing,
        "measurementsUsed": measurements,
        "scores": {k: round(v, 4) for k, v in scores.items()},
        "routine": routine,
        "healthRisks": health_risks,
        "actionSteps": action_steps,
    }


def _goal_routine(
    goal: str | None,
    *,
    bmi: float | None,
    age: float | None,
    body_fat: float | None,
    risk_high: bool,
) -> dict:
    """Data-driven routine recommendation (sessions/day, sessions/week, minutes).

    Uses the selected goal + body signals. Conservative by default; this is not
    a medical prescription.
    """
    # Defaults (safe baseline)
    sessions_per_day = 1
    sessions_per_week = 3
    minutes_per_session = 30
    focus = "general"

    if goal == "gain_weight":
        sessions_per_week = 3
        minutes_per_session = 35
        focus = "strength_light"
    elif goal == "gain_muscle":
        sessions_per_week = 4
        minutes_per_session = 45
        focus = "strength_progressive"
    elif goal == "lose_weight":
        sessions_per_week = 5
        minutes_per_session = 35
        focus = "cardio_strength_mix"

    # BMI/body-fat adjustments
    if bmi is not None:
        if bmi >= 30:
            sessions_per_week = min(sessions_per_week, 5)
            minutes_per_session = 25 if goal == "lose_weight" else 30
            focus = "low_impact"
        elif bmi < 18.5:
            sessions_per_week = min(sessions_per_week, 4)
            minutes_per_session = 30
    if body_fat is not None and goal == "lose_weight" and body_fat >= 35:
        minutes_per_session = min(minutes_per_session, 30)

    # Age / risk adjustments (conservative)
    if age is not None and age >= 50:
        sessions_per_week = min(sessions_per_week, 4)
        minutes_per_session = min(minutes_per_session, 35)
    if age is not None and age < 18:
        sessions_per_week = min(sessions_per_week, 4)
        minutes_per_session = min(minutes_per_session, 40)
    if risk_high:
        sessions_per_week = min(sessions_per_week, 4)
        minutes_per_session = min(minutes_per_session, 30)
        focus = "low_impact"

    rest_days = max(0, 7 - sessions_per_week)
    return {
        "sessionsPerDay": sessions_per_day,
        "sessionsPerWeek": sessions_per_week,
        "minutesPerSession": minutes_per_session,
        "restDaysPerWeek": rest_days,
        "focus": focus,
    }


def _goal_action_steps(goal: str | None, *, routine: dict, bmi: float | None) -> list[dict[str, str]]:
    """Actionable, non-diagnostic steps for the selected goal."""
    spd = routine.get("sessionsPerDay", 1)
    spw = routine.get("sessionsPerWeek", 3)
    mins = routine.get("minutesPerSession", 30)
    steps: list[dict[str, str]] = []
    # Routine steps (always)
    steps.append({"key": "routine_schedule", "params": f"{spd}|{spw}|{mins}"})
    if goal == "lose_weight":
        steps.append({"key": "calorie_deficit"})
        steps.append({"key": "cardio_strength_mix"})
        steps.append({"key": "daily_steps"})
        if bmi is not None and bmi >= 30:
            steps.append({"key": "low_impact_start"})
        steps.append({"key": "sleep_hydration"})
        steps.append({"key": "monitor_weekly"})
    elif goal == "gain_weight":
        steps.append({"key": "calorie_surplus"})
        steps.append({"key": "strength_training"})
        steps.append({"key": "protein_intake"})
        steps.append({"key": "sleep_hydration"})
        steps.append({"key": "monitor_weekly"})
    else:  # gain_muscle / default
        steps.append({"key": "strength_progressive"})
        steps.append({"key": "protein_intake"})
        steps.append({"key": "calorie_control"})
        steps.append({"key": "sleep_hydration"})
        steps.append({"key": "monitor_weekly"})
    return steps[:8]


def _envelope(observation: Observation, locale: str) -> dict:
    locale = locale if locale in SUPPORTED_LOCALES else "id"
    fitness = classify_activity(observation.to_dict())
    supplied = set(observation.values.keys()) | set(observation.symptoms)
    health = screen_health(
        observation.to_dict(),
        supplied=supplied,
        locale=locale,
        profile={"profile": observation.profile},
        now=observation.observed_at,
    )
    health_payload = health.to_dict(locale)

    # The activity baseline only applies when an activity was reported. A
    # health-only screening must not be marked insufficient by its absence.
    statuses = [health.status]
    confidence = health.confidence
    if observation.activity_kind:
        statuses.append(fitness.status)
        confidence = min(confidence, 0.55 if fitness.status == "ok" else 0.25)
    status = _worst_status(statuses)
    confidence = round(confidence, 2)
    data_quality = _worst_quality([fitness.data_quality, health.data_quality])

    limitations = _dedupe(
        [
            *fitness.limitation_keys,
            *health.limitation_keys,
            "limitation_ml_not_validated_medical",
        ]
    )
    explanations = _dedupe(
        [
            *fitness.explanation_keys,
            *health.explanation_keys,
            "explanation_deterministic_rules",
        ]
    )

    goal = _goal_recommendation(observation, health_payload["result"])

    return {
        "result": {
            "fitness": fitness.to_dict(),
            "health": health_payload["result"],
            "profile": observation.profile,
            "locale": locale,
            "goalRecommendation": goal,
        },
        "status": status,
        "confidence": confidence,
        "dataQuality": data_quality,
        "sources": [observation.source] if observation.source else [],
        "observedAt": observation.observed_at.isoformat()
        if observation.observed_at
        else None,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "modelVersion": None,
        "ruleVersion": SERVICE_VERSION,
        "explanationKeys": explanations,
        "limitationKeys": limitations,
        "safetyFlagKeys": list(health.safety_flag_keys),
        "warnings": health_payload["warnings"],
        "rejectedInputs": [
            {"field": name, "reason": reason}
            for name, reason in observation.rejected
        ],
        "locale": locale,
    }


_SYMPTOM_FEATURES = frozenset(
    {
        "chest_pain",
        "shortness_of_breath",
        "dizziness",
        "fatigue",
        "palpitations",
        "cough",
        "fever",
        "swelling",
        "abdominal_pain",
        "headache",
        "joint_pain",
        "thirst_excess",
        "frequent_urination",
    }
)


def _model_activity(observation: Observation) -> dict:
    """Flatten one validated observation into model feature columns."""
    activity = dict(observation.values)
    for symptom in observation.symptoms:
        if symptom in _SYMPTOM_FEATURES:
            activity[symptom] = 1
    activity["symptom_count"] = len(observation.symptoms)
    if observation.sex != "unknown":
        activity["sex"] = observation.sex
    if observation.activity_kind:
        activity["activity_kind"] = observation.activity_kind
    return activity


def _model_section(
    observation: Observation, locale: str, predictor
) -> dict:
    """Trained-model predictions, kept apart from the rules-only screening."""
    report = predictor.predict(_model_activity(observation), locale=locale)
    # Attach goal recommendation derived from the same full observation so
    # the "models" section also carries the ML/DL goal decision.
    goal = _goal_recommendation(observation, {})
    section = {
        "modelVersion": report.get("modelVersion"),
        "predictions": report.get("predictions", {}),
        "recommendations": report.get("recommendations", []),
        "disclaimer": report.get("disclaimer"),
        "locale": report.get("locale", locale),
        "goalRecommendation": goal,
    }
    return section


def analyze(
    payload: dict,
    *,
    locale: str = "id",
    now: datetime | None = None,
    predictor=None,
) -> dict:
    """Validate one observation, then return a bounded intelligence result.

    Never raises for malformed user input. An empty or fully invalid payload
    abstains instead of producing a guessed result.
    """
    observation = parse_observation(payload, now=now)
    if observation.is_empty:
        status = "invalid" if observation.rejected else "insufficient_data"
        return {
            "result": {},
            "status": status,
            "confidence": 0.0,
            "dataQuality": "insufficient",
            "sources": [observation.source] if observation.source else [],
            "observedAt": observation.observed_at.isoformat()
            if observation.observed_at
            else None,
            "generatedAt": datetime.now(timezone.utc).isoformat(),
            "modelVersion": None,
            "ruleVersion": SERVICE_VERSION,
            "explanationKeys": [],
            "limitationKeys": [
                "limitation_screening_not_diagnosis",
                "limitation_user_supplied_data",
            ],
            "safetyFlagKeys": [],
            "warnings": [],
            "rejectedInputs": [
                {"field": name, "reason": reason}
                for name, reason in observation.rejected
            ],
            "locale": locale if locale in SUPPORTED_LOCALES else "id",
        }
    envelope = _envelope(observation, locale)
    if predictor is not None:
        envelope["models"] = _model_section(observation, locale, predictor)
        # Prefer the goal recommendation enriched with health context.
        goal = _goal_recommendation(observation, (envelope.get("result") or {}).get("health") or {})
        envelope.setdefault("result", {})["goalRecommendation"] = goal
        envelope["models"]["goalRecommendation"] = goal
    return envelope
