"""Educational analysis for Sleep Cycle and Calm (mindfulness) modules."""

from __future__ import annotations

import math
from typing import Any

from ..ml.wellness_models import predict_mindfulness_pattern, predict_sleep_quality


def _disclaimer(locale: str) -> str:
    if locale.startswith("en"):
        return "Educational wellness guidance only, not a medical diagnosis."
    return "Panduan kebugaran edukatif, bukan diagnosis medis."


def analyze_sleep(payload: dict[str, Any]) -> dict[str, Any]:
    """Analyze recent sleep sessions and return transparent educational advice."""
    locale = str(payload.get("locale") or "id").lower()
    is_en = locale.startswith("en")
    raw_sessions = payload.get("sessions")
    if not isinstance(raw_sessions, list) or not raw_sessions:
        return {
            "status": "insufficient_data",
            "averageDurationMinutes": 0,
            "averageQualityScore": 0,
            "consistencyScore": 0,
            "recommendedSmartWakeWindowMinutes": 30,
            "sleepDebtMinutes": 0,
            "summary": (
                "Log at least one sleep session to receive personalized guidance."
                if is_en
                else "Catat minimal satu sesi tidur untuk melihat analisis edukatif."
            ),
            "recommendations": [
                "Track tonight's bedtime and wake time."
                if is_en
                else "Catat jam tidur dan jam bangun malam ini."
            ],
            "disclaimer": _disclaimer(locale),
        }

    durations: list[float] = []
    qualities: list[float] = []
    for item in raw_sessions:
        if not isinstance(item, dict):
            continue
        dur = item.get("durationMinutes")
        if isinstance(dur, (int, float)) and 0 < dur <= 1440:
            durations.append(float(dur))
        qual = item.get("qualityScore")
        if isinstance(qual, (int, float)) and 0 <= qual <= 100:
            qualities.append(float(qual))

    if not durations:
        raise ValueError("No valid durationMinutes found in sessions.")

    avg_dur = sum(durations) / len(durations)
    mean_var = sum((d - avg_dur) ** 2 for d in durations) / len(durations)
    std_dev = math.sqrt(mean_var)
    consistency = max(0, min(100, round(100 - (std_dev / 120.0) * 100)))
    avg_quality = round(sum(qualities) / len(qualities)) if qualities else round(
        max(20.0, min(100.0, (avg_dur / 420.0) * 100.0 if avg_dur < 420 else 100.0))
    )
    predicted_next_quality = predict_sleep_quality(avg_dur, std_dev, 0.5, 30.0)
    target_min = 480.0
    debt_per_night = max(0, round(target_min - avg_dur))
    smart_wake = 20 if consistency >= 80 else (30 if consistency >= 55 else 45)

    recs: list[str] = []
    if avg_dur < 420:
        recs.append(
            "Aim for 7-9 hours by starting wind-down 30 minutes earlier."
            if is_en
            else "Targetkan 7-9 jam tidur dengan mulai relaksasi 30 menit lebih awal."
        )
    if consistency < 70:
        recs.append(
            "Keep bedtime and wake time within a 30-minute window daily."
            if is_en
            else "Jaga jadwal tidur dan bangun konsisten dalam selisih 30 menit."
        )
    if not recs:
        recs.append(
            "Great sleep rhythm. Maintain your current bedtime routine."
            if is_en
            else "Ritme tidur sudah baik. Pertahankan rutinitas tidur saat ini."
        )

    summary = (
        f"Average {round(avg_dur)} min sleep, quality {avg_quality}/100, consistency {consistency}/100."
        if is_en
        else f"Rata-rata tidur {round(avg_dur)} mnt, kualitas {avg_quality}/100, konsistensi {consistency}/100."
    )
    return {
        "status": "ok",
        "modelType": "MLPRegressor+ConsistencyIndex",
        "averageDurationMinutes": round(avg_dur),
        "averageQualityScore": avg_quality,
        "predictedNextQualityScore": predicted_next_quality,
        "consistencyScore": consistency,
        "recommendedSmartWakeWindowMinutes": smart_wake,
        "sleepDebtMinutes": debt_per_night,
        "summary": summary,
        "recommendations": recs,
        "disclaimer": _disclaimer(locale),
    }


def analyze_mindfulness(payload: dict[str, Any]) -> dict[str, Any]:
    """Analyze Calm breathing/meditation sessions and recommend next cadence."""
    locale = str(payload.get("locale") or "id").lower()
    is_en = locale.startswith("en")
    raw_sessions = payload.get("sessions")
    if not isinstance(raw_sessions, list) or not raw_sessions:
        return {
            "status": "insufficient_data",
            "totalMinutes": 0,
            "averageStressReduction": None,
            "recommendedPattern": "breathing_box",
            "summary": (
                "Try a 2-minute Box Breathing session (4-4-4-4) to start."
                if is_en
                else "Mulai dengan sesi Box Breathing 2 menit (4-4-4-4)."
            ),
            "disclaimer": _disclaimer(locale),
        }

    total_sec = 0.0
    deltas: list[float] = []
    last_stress_after: float | None = None
    for item in raw_sessions:
        if not isinstance(item, dict):
            continue
        dur = item.get("durationSeconds")
        if isinstance(dur, (int, float)) and 0 < dur <= 7200:
            total_sec += float(dur)
        before = item.get("stressBefore")
        after = item.get("stressAfter")
        if isinstance(before, (int, float)) and isinstance(after, (int, float)):
            deltas.append(float(before) - float(after))
        if isinstance(after, (int, float)) and last_stress_after is None:
            last_stress_after = float(after)

    avg_delta = round(sum(deltas) / len(deltas), 1) if deltas else None
    total_min = total_sec / 60.0
    avg_dur_sec = total_sec / max(1, len(raw_sessions))
    pattern = predict_mindfulness_pattern(
        last_stress_after if last_stress_after is not None else 5.0,
        total_min,
        avg_dur_sec,
    )
    if pattern == "breathing_478":
        tip = (
            "Try 4-7-8 breathing to help slow your pace before rest."
            if is_en
            else "Coba pernapasan 4-7-8 untuk membantu menenangkan tubuh sebelum istirahat."
        )
    elif pattern == "breathing_box":
        tip = (
            "Short 4-4-4-4 box breathing sessions help build a calm daily habit."
            if is_en
            else "Sesi singkat Box Breathing 4-4-4-4 membantu membangun kebiasaan tenang harian."
        )
    else:
        tip = (
            "Keep your steady habit with 5-5 coherent breathing."
            if is_en
            else "Pertahankan kebiasaan baik dengan pernapasan koheren 5-5."
        )

    return {
        "status": "ok",
        "modelType": "MLPClassifier",
        "totalMinutes": round(total_sec / 60.0),
        "averageStressReduction": avg_delta,
        "recommendedPattern": pattern,
        "summary": tip,
        "disclaimer": _disclaimer(locale),
    }
