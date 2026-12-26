"""Educational, data-driven health screening shared by the ML service.

This module never diagnoses disease and never claims to examine an organ. It
only turns measurements and reported symptoms into review signals, and it
says which inputs were actually supplied.

Two interfaces are served from the same result:

- ``to_dict(locale)`` keeps the legacy service envelope
  (``{"result": ..., "warnings": ...}``) used by ``service.py``.
- ``to_report(locale)`` returns the flat, bilingual screening report used by
  the model registry inference path.
"""

from dataclasses import dataclass, field
from datetime import datetime
from math import ceil, isfinite

from ..data.data_quality import assess_observation_quality
from ..localization import message

# Field -> (minimum, maximum) plausibility range. Shared with the observation
# schema so ML, backend, and mobile agree on what is a valid measurement.
SUPPORTED_RANGES: dict[str, tuple[float, float]] = {
    "height_cm": (80, 250),
    "body_weight_kg": (10, 400),
    "waist_cm": (30, 250),
    "body_fat_percent": (1, 75),
    "age_years": (0, 120),
    "heart_rate": (20, 250),
    "average_heart_rate": (20, 250),
    "resting_heart_rate": (20, 200),
    "pulse_rate_bpm": (20, 250),
    "heart_rate_variability_ms": (0, 500),
    "systolic_bp": (40, 300),
    "diastolic_bp": (20, 200),
    "spo2_percent": (50, 100),
    "body_temperature_c": (30, 45),
    "fasting_glucose_mg_dl": (20, 700),
    "hba1c_percent": (3, 20),
    "total_cholesterol_mg_dl": (50, 800),
    "hemoglobin_g_dl": (2, 25),
    "sleep_hours": (0, 24),
    "duration_minutes": (0, 24 * 60),
    "distance_km": (0, 1000),
    "calories": (0, 20000),
}

# Canonical symptom catalog. ``system`` groups the symptom, ``red_flag`` marks
# symptoms that must always trigger an emergency recommendation, and labels
# are bilingual. Aliases are accepted on input but never emitted.
SYMPTOM_CATALOG: dict[str, dict] = {
    "fever": {"system": "immune", "red_flag": False, "label": {"id": "Demam", "en": "Fever"}},
    "fatigue": {"system": "general", "red_flag": False, "label": {"id": "Kelelahan", "en": "Fatigue"}},
    "headache": {"system": "neurological", "red_flag": False, "label": {"id": "Sakit kepala", "en": "Headache"}},
    "dizziness": {"system": "neurological", "red_flag": False, "label": {"id": "Pusing", "en": "Dizziness"}},
    "confusion": {"system": "neurological", "red_flag": True, "label": {"id": "Kebingungan", "en": "Confusion"}},
    "seizure": {"system": "neurological", "red_flag": True, "label": {"id": "Kejang", "en": "Seizure"}},
    "slurred_speech": {"system": "neurological", "red_flag": True, "label": {"id": "Bicara pelo", "en": "Slurred speech"}},
    "vision_changes": {"system": "neurological", "red_flag": False, "label": {"id": "Perubahan penglihatan", "en": "Vision changes"}},
    "numbness": {"system": "neurological", "red_flag": False, "label": {"id": "Kesemutan / mati rasa", "en": "Numbness"}},
    "chest_pain": {"system": "cardiovascular", "red_flag": True, "label": {"id": "Nyeri dada", "en": "Chest pain"}},
    "palpitations": {"system": "cardiovascular", "red_flag": False, "label": {"id": "Jantung berdebar", "en": "Palpitations"}},
    "fainting": {"system": "cardiovascular", "red_flag": True, "label": {"id": "Pingsan", "en": "Fainting"}},
    "shortness_of_breath": {"system": "respiratory", "red_flag": True, "label": {"id": "Sesak napas", "en": "Shortness of breath"}},
    "cough": {"system": "respiratory", "red_flag": False, "label": {"id": "Batuk", "en": "Cough"}},
    "sore_throat": {"system": "respiratory", "red_flag": False, "label": {"id": "Sakit tenggorokan", "en": "Sore throat"}},
    "runny_nose": {"system": "respiratory", "red_flag": False, "label": {"id": "Hidung berair", "en": "Runny nose"}},
    "wheezing": {"system": "respiratory", "red_flag": False, "label": {"id": "Mengi", "en": "Wheezing"}},
    "nausea": {"system": "digestive", "red_flag": False, "label": {"id": "Mual", "en": "Nausea"}},
    "vomiting": {"system": "digestive", "red_flag": False, "label": {"id": "Muntah", "en": "Vomiting"}},
    "diarrhea": {"system": "digestive", "red_flag": False, "label": {"id": "Diare", "en": "Diarrhea"}},
    "constipation": {"system": "digestive", "red_flag": False, "label": {"id": "Sembelit", "en": "Constipation"}},
    "abdominal_pain": {"system": "digestive", "red_flag": False, "label": {"id": "Nyeri perut", "en": "Abdominal pain"}},
    "joint_pain": {"system": "musculoskeletal", "red_flag": False, "label": {"id": "Nyeri sendi", "en": "Joint pain"}},
    "back_pain": {"system": "musculoskeletal", "red_flag": False, "label": {"id": "Nyeri punggung", "en": "Back pain"}},
    "muscle_weakness": {"system": "musculoskeletal", "red_flag": False, "label": {"id": "Kelemahan otot", "en": "Muscle weakness"}},
    "rash": {"system": "skin", "red_flag": False, "label": {"id": "Ruam kulit", "en": "Rash"}},
    "itching": {"system": "skin", "red_flag": False, "label": {"id": "Gatal", "en": "Itching"}},
    "burning_urination": {"system": "urinary", "red_flag": False, "label": {"id": "Nyeri saat kencing", "en": "Burning urination"}},
    "frequent_urination": {"system": "urinary", "red_flag": False, "label": {"id": "Sering kencing", "en": "Frequent urination"}},
    "thirst_excess": {"system": "endocrine", "red_flag": False, "label": {"id": "Haus berlebihan", "en": "Excessive thirst"}},
    "weight_loss": {"system": "endocrine", "red_flag": False, "label": {"id": "Turun berat badan", "en": "Weight loss"}},
    "slow_healing": {"system": "endocrine", "red_flag": False, "label": {"id": "Luka sulit sembuh", "en": "Slow healing"}},
    "anxiety": {"system": "mental_health", "red_flag": False, "label": {"id": "Cemas", "en": "Anxiety"}},
    "insomnia": {"system": "mental_health", "red_flag": False, "label": {"id": "Susah tidur", "en": "Insomnia"}},
    "swelling": {"system": "renal", "red_flag": False, "label": {"id": "Bengkak", "en": "Swelling"}},
}

SYMPTOM_ALIASES = {
    "excessive_thirst": "thirst_excess",
    "leg_swelling": "swelling",
}

ORGAN_SYSTEMS: dict[str, dict[str, tuple[str, ...]]] = {
    "cardiovascular": {
        "symptoms": ("chest_pain", "palpitations", "fainting"),
        "measurements": (
            "systolic_bp", "diastolic_bp", "resting_heart_rate",
            "average_heart_rate", "pulse_rate_bpm", "heart_rate_variability_ms",
        ),
    },
    "respiratory": {
        "symptoms": ("shortness_of_breath", "cough", "wheezing"),
        "measurements": ("spo2_percent",),
    },
    "metabolic": {
        "symptoms": ("thirst_excess", "frequent_urination", "fatigue"),
        "measurements": (
            "fasting_glucose_mg_dl", "hba1c_percent", "body_weight_kg",
            "height_cm", "waist_cm",
        ),
    },
    "neurological": {
        "symptoms": ("headache", "dizziness", "slurred_speech", "seizure"),
        "measurements": (),
    },
    "digestive": {
        "symptoms": ("abdominal_pain", "nausea", "vomiting", "diarrhea"),
        "measurements": (),
    },
    "musculoskeletal": {
        "symptoms": ("joint_pain", "back_pain", "muscle_weakness"),
        "measurements": ("activity_kind", "duration_minutes"),
    },
    "renal": {
        "symptoms": ("swelling",),
        "measurements": ("systolic_bp", "diastolic_bp"),
    },
    "endocrine": {
        "symptoms": ("fatigue", "thirst_excess", "frequent_urination"),
        "measurements": ("hba1c_percent", "heart_rate_variability_ms"),
    },
    "hematologic": {
        "symptoms": ("fatigue",),
        "measurements": ("hemoglobin_g_dl",),
    },
    "immune": {
        "symptoms": ("fever",),
        "measurements": ("body_temperature_c",),
    },
    "mental_health": {
        "symptoms": ("fatigue", "dizziness", "anxiety", "insomnia"),
        "measurements": ("sleep_hours",),
    },
}

BMI_CATEGORIES = {
    "underweight": (0.0, 18.5),
    "ideal": (18.5, 25.0),
    "overweight": (25.0, 30.0),
    "obese": (30.0, 100.0),
}

# WHO adult obesity classes. ``class_iii`` has no upper bound.
OBESITY_CLASSES = {
    "class_i": (30.0, 35.0),
    "class_ii": (35.0, 40.0),
    "class_iii": (40.0, float("inf")),
}

# Stable order and metadata of the educational risk indicators derived from
# the body profile plus any supplied measurements.
RISK_CONDITIONS = (
    "type_2_diabetes",
    "hypertension",
    "cardiovascular_disease",
    "sleep_apnea",
    "osteoarthritis",
    "fatty_liver_disease",
)

PLAN_STEP_PHASES = {
    "plan_supervised_program": "start",
    "plan_medical_clearance": "start",
    "plan_nutrition_deficit": "start",
    "plan_low_impact_activity": "start",
    "plan_gain_nutrition": "start",
    "plan_maintain_nutrition": "start",
    "plan_maintain_activity": "start",
    "plan_strength_twice": "build",
    "plan_monitor_progress": "maintain",
}

BODY_PROFILE_FIELDS = ("height_cm", "body_weight_kg")

_ACTIVE_KINDS = frozenset(
    {
        "walking", "outdoor_walking", "indoor_walking", "nordic_walking",
        "hiking", "fitness", "gym", "home_workout", "workout", "strength",
        "cycling", "road_cycling", "mountain_biking", "swimming", "running",
        "outdoor_running", "indoor_running", "jogging",
    }
)


def bmi_category(bmi: float) -> str:
    for key, (low, high) in BMI_CATEGORIES.items():
        if low <= bmi < high:
            return key
    return "obese"


def obesity_class(bmi: float | None) -> str | None:
    if bmi is None:
        return None
    for key, (low, high) in OBESITY_CLASSES.items():
        if low <= bmi < high:
            return key
    return None


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not isfinite(number):
        return None
    return number


def _supplied_number(activity: dict, supplied: set[str], key: str) -> float | None:
    if key not in supplied:
        return None
    return _finite_number(activity.get(key))


def _risk_level(score: int) -> str:
    if score < 25:
        return "low"
    if score < 50:
        return "moderate"
    if score < 70:
        return "high"
    return "very_high"


def _bmi_score(bmi: float, scale: tuple[int, int, int, int, int]) -> int:
    under, overweight, class_i, class_ii, class_iii = scale
    if bmi < 25:
        return under
    if bmi < 30:
        return overweight
    if bmi < 35:
        return class_i
    if bmi < 40:
        return class_ii
    return class_iii


def _risk_indicators(
    *,
    bmi: float | None,
    flags: dict[str, bool],
    symptoms: set[str],
    measurement_supplied: set[str],
    activity: dict,
    sex: str,
) -> tuple[dict, ...]:
    """Educational risk-factor indicators, never disease probabilities."""
    bmi_known = bmi is not None
    bp_high = bool(flags.get("bloodPressure"))
    glucose_high = bool(flags.get("glucose"))

    waist = _supplied_number(activity, measurement_supplied, "waist_cm")
    waist_high = False
    if waist is not None and waist > 0:
        waist_limit = 90.0 if sex != "female" else 80.0
        waist_high = waist >= waist_limit

    age = _supplied_number(activity, measurement_supplied, "age_years")
    if age is not None and age <= 0:
        age = None

    sleep = _supplied_number(activity, measurement_supplied, "sleep_hours")
    sleep_low = sleep is not None and sleep < 7
    joint = bool({"joint_pain", "back_pain"} & symptoms) or bool(
        "joint_pain" in measurement_supplied
    )

    params: dict[str, object] = {}
    if waist is not None:
        params["waist"] = f"{waist:.0f}"
    if age is not None:
        params["age"] = f"{age:.0f}"

    def factor_keys(*keys: str) -> tuple[str, ...]:
        return tuple(key for key in keys if key)

    specs: dict[str, dict] = {
        "type_2_diabetes": {
            "driver": bmi_known or glucose_high or waist_high,
            "score": (
                _bmi_score(bmi, (8, 32, 55, 68, 80)) if bmi_known else 0
            )
            + (18 if glucose_high else 0)
            + (6 if waist_high else 0)
            + (5 if age is not None and age >= 45 else 0),
            "factor_keys": factor_keys(
                "risk_factor_glucose" if glucose_high else "",
                "risk_factor_waist" if waist_high else "",
                "risk_factor_age" if age is not None and age >= 45 else "",
            ),
            "evidence": factor_keys(
                "bmi" if bmi_known else "",
                "obesity_class" if bmi is not None and bmi >= 30 else "",
                "glucose" if glucose_high else "",
                "waist" if waist_high else "",
                "age" if age is not None and age >= 45 else "",
            ),
        },
        "hypertension": {
            "driver": bmi_known or bp_high,
            "score": (
                _bmi_score(bmi, (6, 28, 48, 58, 68)) if bmi_known else 0
            )
            + (22 if bp_high else 0)
            + (5 if age is not None and age >= 45 else 0),
            "factor_keys": factor_keys(
                "risk_factor_blood_pressure" if bp_high else "",
                "risk_factor_age" if age is not None and age >= 45 else "",
            ),
            "evidence": factor_keys(
                "bmi" if bmi_known else "",
                "obesity_class" if bmi is not None and bmi >= 30 else "",
                "blood_pressure" if bp_high else "",
                "age" if age is not None and age >= 45 else "",
            ),
        },
        "cardiovascular_disease": {
            "driver": bmi_known or bp_high or glucose_high or sleep_low,
            "score": (
                _bmi_score(bmi, (6, 25, 45, 56, 68)) if bmi_known else 0
            )
            + (18 if bp_high else 0)
            + (12 if glucose_high else 0)
            + (5 if age is not None and age >= 45 else 0)
            + (4 if sleep_low else 0),
            "factor_keys": factor_keys(
                "risk_factor_blood_pressure" if bp_high else "",
                "risk_factor_glucose" if glucose_high else "",
                "risk_factor_sleep" if sleep_low else "",
                "risk_factor_age" if age is not None and age >= 45 else "",
            ),
            "evidence": factor_keys(
                "bmi" if bmi_known else "",
                "obesity_class" if bmi is not None and bmi >= 30 else "",
                "blood_pressure" if bp_high else "",
                "glucose" if glucose_high else "",
                "sleep" if sleep_low else "",
                "age" if age is not None and age >= 45 else "",
            ),
        },
        "sleep_apnea": {
            "driver": bmi_known or waist_high,
            "score": (
                _bmi_score(bmi, (4, 25, 50, 65, 80)) if bmi_known else 0
            )
            + (8 if waist_high else 0)
            + (5 if sleep_low else 0)
            + (4 if sex == "male" else 0)
            + (5 if age is not None and age >= 45 else 0),
            "factor_keys": factor_keys(
                "risk_factor_waist" if waist_high else "",
                "risk_factor_sleep" if sleep_low else "",
                "risk_factor_male" if sex == "male" else "",
                "risk_factor_age" if age is not None and age >= 45 else "",
            ),
            "evidence": factor_keys(
                "bmi" if bmi_known else "",
                "obesity_class" if bmi is not None and bmi >= 30 else "",
                "waist" if waist_high else "",
                "sleep" if sleep_low else "",
                "sex" if sex == "male" else "",
                "age" if age is not None and age >= 45 else "",
            ),
        },
        "osteoarthritis": {
            "driver": bmi_known or joint,
            "score": (
                _bmi_score(bmi, (4, 25, 45, 60, 72)) if bmi_known else 0
            )
            + (10 if joint else 0)
            + (5 if age is not None and age >= 50 else 0),
            "factor_keys": factor_keys(
                "risk_factor_joint" if joint else "",
                "risk_factor_age" if age is not None and age >= 50 else "",
            ),
            "evidence": factor_keys(
                "bmi" if bmi_known else "",
                "obesity_class" if bmi is not None and bmi >= 30 else "",
                "joint" if joint else "",
                "age" if age is not None and age >= 50 else "",
            ),
        },
        "fatty_liver_disease": {
            "driver": bmi_known or glucose_high or waist_high,
            "score": (
                _bmi_score(bmi, (4, 25, 48, 62, 76)) if bmi_known else 0
            )
            + (12 if glucose_high else 0)
            + (6 if waist_high else 0),
            "factor_keys": factor_keys(
                "risk_factor_glucose" if glucose_high else "",
                "risk_factor_waist" if waist_high else "",
            ),
            "evidence": factor_keys(
                "bmi" if bmi_known else "",
                "obesity_class" if bmi is not None and bmi >= 30 else "",
                "glucose" if glucose_high else "",
                "waist" if waist_high else "",
            ),
        },
    }

    indicators: list[dict] = []
    for condition in RISK_CONDITIONS:
        spec = specs[condition]
        if not spec["driver"]:
            continue
        score = max(0, min(95, int(spec["score"])))
        indicators.append(
            {
                "id": condition,
                "level": _risk_level(score),
                "score": score,
                "bmi": bmi,
                "factor_keys": spec["factor_keys"],
                "params": dict(params),
                "evidence": spec["evidence"],
            }
        )
    return tuple(indicators)


def _activity_factor(activity_kind: object) -> tuple[float, str]:
    kind = str(activity_kind or "").strip().lower()
    if kind in _ACTIVE_KINDS:
        return 1.375, "plan_assumption_activity_light"
    return 1.2, "plan_assumption_activity_sedentary"


def _calorie_plan(
    *,
    activity: dict,
    height_cm: float,
    weight_kg: float,
    bmi: float,
    measurement_supplied: set[str],
) -> dict:
    """Mifflin-St Jeor estimate with explicit assumptions and a safe deficit."""
    age_value = _supplied_number(activity, measurement_supplied, "age_years")
    age_assumed = age_value is None or age_value <= 0
    age = 30.0 if age_assumed else float(age_value)

    sex_raw = str(activity.get("sex", "unknown") or "unknown").strip().lower()
    sex_assumed = sex_raw not in {"male", "female"}
    if sex_raw == "male":
        constant = 5.0
    elif sex_raw == "female":
        constant = -161.0
    else:
        constant = -78.0

    bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age + constant
    factor, activity_assumption = _activity_factor(activity.get("activity_kind"))
    maintenance = bmr * factor

    if bmi < 18.5:
        goal = "gain_weight"
        target = maintenance + 300
    elif bmi >= 25:
        goal = "lose_weight"
        floor = 1500.0 if sex_raw == "male" else 1200.0 if sex_raw == "female" else 1400.0
        target = max(floor, maintenance - 500)
    else:
        goal = "maintain"
        target = maintenance

    adjustment = round(target - maintenance)
    if goal == "lose_weight":
        weekly = round(-abs(adjustment) * 7 / 7700, 2)
    elif goal == "gain_weight":
        weekly = round(adjustment * 7 / 7700, 2)
    else:
        weekly = 0.0

    assumptions = [activity_assumption]
    if age_assumed:
        assumptions.append("plan_assumption_age_30")
    if sex_assumed:
        assumptions.append("plan_assumption_sex_neutral")

    ideal_max = 24.9 * (height_cm / 100) ** 2
    if bmi >= 30:
        protein_reference = min(weight_kg, ideal_max)
        assumptions.append("plan_assumption_protein_target_weight")
    else:
        protein_reference = weight_kg
    protein_factor = 1.6 if goal == "lose_weight" else 1.8 if goal == "gain_weight" else 1.2

    return {
        "goal": goal,
        "bmr": round(bmr),
        "maintenance_calories": round(maintenance),
        "target_calories": round(target),
        "daily_adjustment_calories": adjustment,
        "deficit_calories": abs(adjustment) if goal == "lose_weight" else 0,
        "estimated_weekly_change_kg": weekly,
        "protein_target_g": round(protein_reference * protein_factor),
        "water_target_ml": min(4000, max(1500, round(weight_kg * 35))),
        "assumption_keys": tuple(assumptions),
    }


def _weight_loss_plan(
    *,
    height_cm: float,
    weight_kg: float,
    bmi: float,
    obesity: str | None,
    flags: dict[str, bool],
    symptoms: set[str],
) -> dict:
    ideal_min = 18.5 * (height_cm / 100) ** 2
    ideal_max = 24.9 * (height_cm / 100) ** 2

    if bmi < 18.5:
        goal = "gain_weight"
        steps = ("plan_gain_nutrition", "plan_strength_twice", "plan_monitor_progress")
        milestones = ()
    elif bmi < 25:
        goal = "maintain"
        steps = ("plan_maintain_nutrition", "plan_maintain_activity", "plan_monitor_progress")
        milestones = ()
    else:
        goal = "lose_weight"
        ordered: list[str] = []
        if obesity == "class_iii":
            ordered.append("plan_supervised_program")
        if bmi >= 30 or flags.get("bloodPressure") or flags.get("glucose"):
            ordered.append("plan_medical_clearance")
        ordered.extend(
            [
                "plan_nutrition_deficit",
                "plan_low_impact_activity",
                "plan_strength_twice",
                "plan_monitor_progress",
            ]
        )
        steps = tuple(ordered)
        milestones_list: list[dict] = []
        for percent in (5, 10):
            loss = weight_kg * percent / 100
            milestones_list.append(
                {
                    "percent": percent,
                    "weight_kg": round(weight_kg - loss, 1),
                    "delta_kg": round(-loss, 1),
                    "weeks_min": max(1, ceil(loss / 1.0)),
                    "weeks_max": max(1, ceil(loss / 0.5)),
                }
            )
        milestones = tuple(milestones_list)

    if goal == "lose_weight":
        safety_keys: list[str] = ["plan_safety_stop", "plan_safety_gradual"]
        if obesity == "class_iii":
            safety_keys.append("plan_supervision_bmi40")
    elif goal == "gain_weight":
        safety_keys = ["plan_safety_stop", "plan_safety_gradual"]
    else:
        safety_keys = ["plan_safety_stop"]

    return {
        "goal": goal,
        "personalized": True,
        "current_weight_kg": round(weight_kg, 1),
        "target_min_kg": round(ideal_min, 1),
        "target_max_kg": round(ideal_max, 1),
        "excess_weight_kg": round(max(0.0, weight_kg - ideal_max), 1),
        "milestones": milestones,
        "steps": tuple({"phase": PLAN_STEP_PHASES[key], "key": key} for key in steps),
        "safety_keys": tuple(safety_keys),
    }


@dataclass(frozen=True)
class HealthScreening:
    # Legacy service contract.
    status: str
    confidence: float
    data_quality: str
    limitation_keys: tuple[str, ...]
    explanation_keys: tuple[str, ...]
    safety_flag_keys: tuple[str, ...]
    # Detailed screening report.
    bmi: float | None
    bmi_category: str
    ideal_weight_min_kg: float | None
    ideal_weight_max_kg: float | None
    height_reference_cm: float | None
    flags: dict[str, bool] = field(default_factory=dict)
    organ_screening: dict[str, dict] = field(default_factory=dict)
    evidence: tuple[str, ...] = field(default_factory=tuple)
    symptom_risk: str = "unknown"
    warning_keys: tuple[str, ...] = field(default_factory=tuple)
    # Body-profile insight, always derived only from supplied inputs.
    obesity_class: str | None = None
    health_risk_level: str = "unknown"
    risk_indicators: tuple[dict, ...] = field(default_factory=tuple)
    calorie_plan: dict | None = None
    weight_loss_plan: dict | None = None
    body_profile_complete: bool = False
    supplied_inputs: tuple[str, ...] = field(default_factory=tuple)
    missing_inputs: tuple[str, ...] = field(default_factory=tuple)
    recommendation_keys: tuple[str, ...] = field(default_factory=tuple)

    def _risk_indicators_report(self, locale: str) -> list[dict]:
        report: list[dict] = []
        for item in self.risk_indicators:
            params = dict(item.get("params") or {})
            factors: list[str] = []
            bmi_value = item.get("bmi")
            if bmi_value is not None:
                params.setdefault("bmi", f"{float(bmi_value):.1f}")
                params.setdefault(
                    "category",
                    message(f"bmi_{bmi_category(float(bmi_value))}", locale).lower(),
                )
                factors.append(message("risk_factor_bmi", locale).format(**params))
            for key in item["factor_keys"]:
                factors.append(message(key, locale).format(**params))
            report.append(
                {
                    "id": item["id"],
                    "label": message(f"condition_{item['id']}", locale),
                    "level": item["level"],
                    "levelLabel": message(f"risk_{item['level']}", locale),
                    "score": item["score"],
                    "factors": factors,
                    "evidence": list(item["evidence"]),
                }
            )
        return report

    def _calorie_report(self, locale: str) -> dict | None:
        plan = self.calorie_plan
        if plan is None:
            return None
        return {
            "goal": plan["goal"],
            "goalLabel": message(f"goal_{plan['goal']}", locale),
            "bmr": plan["bmr"],
            "maintenanceCalories": plan["maintenance_calories"],
            "targetCalories": plan["target_calories"],
            "dailyAdjustmentCalories": plan["daily_adjustment_calories"],
            "deficitCalories": plan["deficit_calories"],
            "estimatedWeeklyChangeKg": plan["estimated_weekly_change_kg"],
            "proteinTargetG": plan["protein_target_g"],
            "waterTargetMl": plan["water_target_ml"],
            "assumptions": [
                message(key, locale) for key in plan["assumption_keys"]
            ],
            "note": message("calorie_plan_note", locale),
        }

    def _plan_report(self, locale: str) -> dict | None:
        plan = self.weight_loss_plan
        if plan is None:
            return None
        milestones = []
        for milestone in plan["milestones"]:
            milestones.append(
                {
                    "percent": milestone["percent"],
                    "label": message("plan_milestone_label", locale).format(
                        percent=milestone["percent"]
                    ),
                    "weightKg": milestone["weight_kg"],
                    "deltaKg": milestone["delta_kg"],
                    "weeksMin": milestone["weeks_min"],
                    "weeksMax": milestone["weeks_max"],
                    "weeksLabel": message("plan_weeks_range", locale).format(
                        weeksMin=milestone["weeks_min"],
                        weeksMax=milestone["weeks_max"],
                    ),
                }
            )
        steps = [
            {
                "phase": step["phase"],
                "phaseLabel": message(f"plan_phase_{step['phase']}", locale),
                "title": message(f"{step['key']}_title", locale),
                "detail": message(f"{step['key']}_detail", locale),
            }
            for step in plan["steps"]
        ]
        return {
            "goal": plan["goal"],
            "goalLabel": message(f"goal_{plan['goal']}", locale),
            "personalized": plan["personalized"],
            "currentWeightKg": plan["current_weight_kg"],
            "targetWeightKg": {
                "min": plan["target_min_kg"],
                "max": plan["target_max_kg"],
            },
            "excessWeightKg": plan["excess_weight_kg"],
            "benefitNote": message("plan_benefit_note", locale),
            "milestones": milestones,
            "steps": steps,
            "safetyNotes": [
                message(key, locale) for key in plan["safety_keys"]
            ],
        }

    def _report(self, locale: str) -> dict:
        category = self.bmi_category
        category_key = f"bmi_{category}" if category != "unknown" else "bmi_unknown"
        obesity = self.obesity_class
        ideal_weight = None
        if self.ideal_weight_min_kg is not None and self.ideal_weight_max_kg is not None:
            ideal_weight = {
                "min": round(self.ideal_weight_min_kg, 1),
                "max": round(self.ideal_weight_max_kg, 1),
            }
        return {
            "bmi": round(self.bmi, 2) if self.bmi is not None else None,
            "bmiCategory": category,
            "bmiCategoryLabel": message(category_key, locale),
            "obesityClass": obesity,
            "obesityClassLabel": (
                message(f"obesity_{obesity}", locale) if obesity else None
            ),
            "heightReferenceCm": (
                round(self.height_reference_cm, 1)
                if self.height_reference_cm is not None
                else None
            ),
            "idealWeightKg": ideal_weight,
            "bodyProfile": {
                "complete": self.body_profile_complete,
                "suppliedInputs": list(self.supplied_inputs),
                "missingInputs": list(self.missing_inputs),
            },
            "healthRiskLevel": self.health_risk_level,
            "healthRiskLabel": message(
                f"risk_{self.health_risk_level}", locale
            ),
            "riskIndicators": self._risk_indicators_report(locale),
            "riskIndicatorsNote": message("risk_indicator_note", locale),
            "caloriePlan": self._calorie_report(locale),
            "weightLossPlan": self._plan_report(locale),
            "recommendations": [
                message(key, locale) for key in self.recommendation_keys
            ],
            "symptomRisk": self.symptom_risk,
            "vitalFlags": self.flags,
            "organSystems": {
                system: {
                    "status": entry["status"],
                    "statusLabel": message(f"status_{entry['status']}", locale),
                    "evidence": entry["evidence"],
                    "note": message("organ_inferred", locale),
                }
                for system, entry in self.organ_screening.items()
            },
            "evidence": list(self.evidence),
            "screeningOnly": True,
        }

    def to_report(self, locale: str = "id") -> dict:
        """Flat bilingual report used by the model registry inference path."""
        return {
            **self._report(locale),
            "status": self.status,
            "confidence": self.confidence,
            "dataQuality": self.data_quality,
            "limitationKeys": list(self.limitation_keys),
            "explanationKeys": list(self.explanation_keys),
            "safetyFlagKeys": list(self.safety_flag_keys),
            "warnings": [message(key, locale) for key in self.warning_keys],
        }

    def to_dict(self, locale: str = "id") -> dict:
        """Legacy envelope consumed by ``service.py``."""
        return {
            "result": self._report(locale),
            "warnings": [message(key, locale) for key in self.warning_keys],
        }


def _normalized_symptoms(activity: dict, supplied: set[str]) -> set[str]:
    raw = activity.get("symptoms")
    found: set[str] = set()
    if isinstance(raw, (list, tuple, set)):
        found.update(str(item).strip().lower() for item in raw)
    elif isinstance(raw, dict):
        found.update(
            str(key).strip().lower() for key, value in raw.items() if value
        )
    for symptom_id in SYMPTOM_CATALOG:
        if int(_finite_number(activity.get(symptom_id)) or 0) == 1:
            found.add(symptom_id)
    for alias, canonical in SYMPTOM_ALIASES.items():
        if int(_finite_number(activity.get(alias)) or 0) == 1 or alias in found:
            found.add(canonical)
            found.discard(alias)
    return {item for item in found if item in SYMPTOM_CATALOG}


def _measurement_signal(name: str, value: float, activity: dict) -> bool:
    if name == "systolic_bp":
        return value >= 140
    if name == "diastolic_bp":
        return value >= 90
    if name == "resting_heart_rate":
        return value >= 100
    if name == "average_heart_rate":
        return value >= 190
    if name == "pulse_rate_bpm":
        return value >= 100
    if name == "heart_rate_variability_ms":
        return value < 20
    if name == "spo2_percent":
        return value < 92
    if name == "fasting_glucose_mg_dl":
        return value >= 126
    if name == "hba1c_percent":
        return value >= 6.5
    if name == "body_temperature_c":
        return value >= 38
    if name == "hemoglobin_g_dl":
        sex = str(activity.get("sex", "other"))
        return value < (13.0 if sex == "male" else 12.0)
    if name == "sleep_hours":
        return value < 6
    return False


def screen_health(
    activity: dict,
    supplied: set[str] | None = None,
    locale: str = "id",
    profile: dict | None = None,
    now: datetime | None = None,
) -> HealthScreening:
    raw_supplied = set(supplied if supplied is not None else activity.keys())
    # Only real, numeric measurements count as supplied. Metadata keys such as
    # ``profile`` or ``activity_kind`` must not inflate confidence or turn a
    # default-filled field into a user-specific measurement.
    measurement_supplied = {
        key
        for key in raw_supplied
        if key in SUPPORTED_RANGES and _finite_number(activity.get(key)) is not None
    }
    symptoms = _normalized_symptoms(activity, raw_supplied)
    supplied = measurement_supplied | symptoms

    height_cm = _supplied_number(activity, measurement_supplied, "height_cm")
    weight_kg = _supplied_number(activity, measurement_supplied, "body_weight_kg")
    if height_cm is not None and height_cm <= 0:
        height_cm = None
    if weight_kg is not None and weight_kg <= 0:
        weight_kg = None

    height_m = height_cm / 100 if height_cm is not None else None
    body_profile_complete = height_m is not None and weight_kg is not None
    bmi = weight_kg / (height_m * height_m) if body_profile_complete else None
    bmi_cat = bmi_category(bmi) if bmi is not None else "unknown"
    obesity = obesity_class(bmi)
    ideal_min = 18.5 * height_m * height_m if height_m is not None else None
    ideal_max = 24.9 * height_m * height_m if height_m is not None else None

    quality = assess_observation_quality(activity, now=now)
    if not supplied:
        status = "insufficient_data"
        confidence = 0.0
    elif quality.stale:
        status = "stale"
        confidence = 0.35
    else:
        status = "ok"
        confidence = min(0.9, 0.35 + len(supplied) * 0.04)
    if profile and profile.get("profile") not in (None, "general"):
        confidence = round(max(0.0, confidence - 0.05), 2)

    flags = {
        "bloodPressure": (
            float(activity.get("systolic_bp", 0) or 0) >= 140
            or float(activity.get("diastolic_bp", 0) or 0) >= 90
        )
        if {"systolic_bp", "diastolic_bp"} & measurement_supplied
        else False,
        "heartRate": (
            float(activity.get("resting_heart_rate", 0) or 0) >= 100
            or float(activity.get("pulse_rate_bpm", 0) or 0) >= 100
        )
        if {"resting_heart_rate", "pulse_rate_bpm"} & measurement_supplied
        else False,
        "glucose": (
            float(activity.get("fasting_glucose_mg_dl", 0) or 0) >= 126
            or float(activity.get("hba1c_percent", 0) or 0) >= 6.5
        )
        if {"fasting_glucose_mg_dl", "hba1c_percent"} & measurement_supplied
        else False,
        "oxygen": (
            float(activity.get("spo2_percent", 100) or 100) < 92
        )
        if "spo2_percent" in measurement_supplied
        else False,
        "temperature": (
            float(activity.get("body_temperature_c", 0) or 0) >= 38
        )
        if "body_temperature_c" in measurement_supplied
        else False,
        "bmi": bmi is not None and (bmi >= 30 or bmi < 18.5),
    }

    organ_screening: dict[str, dict] = {}
    evidence: list[str] = []
    for system, spec in ORGAN_SYSTEMS.items():
        observed: list[str] = []
        has_input = False
        for symptom in spec["symptoms"]:
            if symptom in supplied:
                has_input = True
                if symptom in symptoms:
                    observed.append(symptom)
        for measurement in spec["measurements"]:
            if measurement in measurement_supplied:
                has_input = True
                value = activity.get(measurement)
                if (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and _measurement_signal(measurement, float(value), activity)
                ):
                    observed.append(measurement)
        if observed:
            organ_status = "signal"
            evidence.extend(observed)
        elif has_input:
            organ_status = "reference"
        else:
            organ_status = "insufficient"
        organ_screening[system] = {
            "status": organ_status,
            "evidence": observed,
        }

    red_flags = sorted(
        symptom for symptom in symptoms
        if SYMPTOM_CATALOG[symptom]["red_flag"]
    )
    symptom_risk = (
        "emergency"
        if red_flags
        else "high"
        if len(symptoms) >= 3
        else "moderate"
        if symptoms
        else "low"
    )

    sex = str(activity.get("sex", "unknown") or "unknown").strip().lower()
    indicators = _risk_indicators(
        bmi=bmi,
        flags=flags,
        symptoms=symptoms,
        measurement_supplied=measurement_supplied,
        activity=activity,
        sex=sex,
    )
    indicator_levels = {item["level"] for item in indicators}
    if red_flags or "very_high" in indicator_levels:
        health_risk = "very_high"
    elif "high" in indicator_levels or symptom_risk in {"high", "emergency"}:
        health_risk = "high"
    elif "moderate" in indicator_levels or symptom_risk == "moderate":
        health_risk = "moderate"
    elif bmi is not None or measurement_supplied or symptoms:
        health_risk = "low"
    else:
        health_risk = "unknown"

    calorie_plan = None
    weight_loss_plan = None
    if body_profile_complete and height_cm is not None and weight_kg is not None and bmi is not None:
        calorie_plan = _calorie_plan(
            activity=activity,
            height_cm=height_cm,
            weight_kg=weight_kg,
            bmi=bmi,
            measurement_supplied=measurement_supplied,
        )
        weight_loss_plan = _weight_loss_plan(
            height_cm=height_cm,
            weight_kg=weight_kg,
            bmi=bmi,
            obesity=obesity,
            flags=flags,
            symptoms=symptoms,
        )

    recommendation_keys: list[str] = []
    if flags["bloodPressure"] or flags["heartRate"]:
        recommendation_keys.append("rec_cardio")
    if flags["glucose"]:
        recommendation_keys.append("rec_metabolic")
    if symptom_risk in {"moderate", "high", "emergency"}:
        recommendation_keys.append("rec_symptoms")
    sleep = _supplied_number(activity, measurement_supplied, "sleep_hours")
    if sleep is not None and sleep < 7:
        recommendation_keys.append("rec_sleep")
    if obesity == "class_iii":
        recommendation_keys.append("rec_weight_supervision")
    elif bmi is not None and bmi >= 25:
        recommendation_keys.append("rec_weight_plan")
    elif bmi is not None and bmi < 18.5:
        recommendation_keys.append("rec_weight_gain")
    if indicator_levels & {"high", "very_high"} or red_flags:
        recommendation_keys.append("rec_medical_review")

    safety_flags: list[str] = []
    if red_flags:
        safety_flags.append("safety_emergency_red_flag")
    if flags["bloodPressure"]:
        safety_flags.append("safety_high_blood_pressure")
    if flags["oxygen"]:
        safety_flags.append("safety_low_oxygen")
    if flags["temperature"]:
        safety_flags.append("safety_fever")

    warning_keys = ["screening_only", "organ_inferred", "consult"]
    if red_flags:
        warning_keys.append("emergency")
    if quality.quality == "insufficient":
        warning_keys.append("insufficient_data")

    limitation_keys = [
        "limitation_screening_not_diagnosis",
        "limitation_user_supplied_data",
        "limitation_organ_inferred",
    ]
    explanation_keys = ["explanation_deterministic_screening"]

    return HealthScreening(
        status=status,
        confidence=round(confidence, 2),
        data_quality=quality.quality,
        limitation_keys=tuple(limitation_keys),
        explanation_keys=tuple(explanation_keys),
        safety_flag_keys=tuple(dict.fromkeys(safety_flags)),
        bmi=bmi,
        bmi_category=bmi_cat,
        ideal_weight_min_kg=ideal_min,
        ideal_weight_max_kg=ideal_max,
        height_reference_cm=height_cm,
        flags=flags,
        organ_screening=organ_screening,
        evidence=tuple(dict.fromkeys(evidence)),
        symptom_risk=symptom_risk,
        warning_keys=tuple(dict.fromkeys(warning_keys)),
        obesity_class=obesity,
        health_risk_level=health_risk,
        risk_indicators=indicators,
        calorie_plan=calorie_plan,
        weight_loss_plan=weight_loss_plan,
        body_profile_complete=body_profile_complete,
        supplied_inputs=tuple(sorted(measurement_supplied | symptoms)),
        missing_inputs=tuple(
            key for key in BODY_PROFILE_FIELDS if key not in measurement_supplied
        ),
        recommendation_keys=tuple(dict.fromkeys(recommendation_keys)),
    )
