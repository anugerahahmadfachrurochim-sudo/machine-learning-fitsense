"""Explainable, bounded plans for the three supported fitness goals."""

from datetime import datetime, timezone
from typing import Any

from ..domain.health_screening import screen_health
from ..domain.observation_schema import parse_observation
from ..domain.body_intelligence import recommend_goal
from ..localization import message, normalize_locale

SUPPORTED_GOALS = ("gain_weight", "gain_muscle", "lose_weight")
RULE_VERSION = "goal-plan-rules-v1"
MODEL_VERSION = "goal-plan-v1"

_CONTENT = {
    "gain_weight": {
        "title": {"id": "Rencana menambah berat badan", "en": "Weight-gain plan"},
        "summary": {
            "id": "Naikkan berat secara bertahap dengan kalori berkualitas dan latihan kekuatan.",
            "en": "Increase weight gradually with quality calories and strength training.",
        },
        "category": "gym",
        "plans": ["strength-beginner", "strength-full-body"],
        "steps": [
            ("baseline", "Tetapkan baseline", "Catat berat, tinggi, dan kemampuan awal."),
            ("nutrition", "Tambah kalori berkualitas", "Tambah kalori secara bertahap dari makanan bergizi."),
            ("strength", "Latihan kekuatan", "Latih kelompok otot besar dengan teknik terkontrol."),
            ("recovery", "Pulihkan tubuh", "Tidur cukup dan beri jeda antar kelompok otot."),
            ("review", "Tinjau mingguan", "Evaluasi berat dan performa setiap minggu."),
        ],
    },
    "gain_muscle": {
        "title": {"id": "Rencana menambah otot", "en": "Muscle-gain plan"},
        "summary": {
            "id": "Bangun otot dengan progressive overload, protein cukup, dan pemulihan.",
            "en": "Build muscle with progressive overload, enough protein, and recovery.",
        },
        "category": "gym",
        "plans": ["hypertrophy-beginner", "strength-full-body"],
        "steps": [
            ("baseline", "Ukur baseline", "Catat beban, repetisi, dan teknik awal."),
            ("technique", "Kuasai teknik", "Gunakan rentang gerak nyaman dan tempo terkontrol."),
            ("progression", "Progressive overload", "Tambah repetisi atau beban sedikit demi sedikit."),
            ("protein", "Cukupi protein", "Sebarkan asupan protein sepanjang hari."),
            ("recovery", "Prioritaskan recovery", "Tidur cukup dan istirahatkan otot yang sama minimal 48 jam."),
        ],
    },
    "lose_weight": {
        "title": {"id": "Rencana mengurangi berat badan", "en": "Weight-loss plan"},
        "summary": {
            "id": "Turunkan berat secara bertahap dengan defisit moderat, latihan, dan pemantauan.",
            "en": "Lose weight gradually with a moderate deficit, exercise, and tracking.",
        },
        "category": "fitness",
        "plans": ["low-impact-cardio", "hiit-beginner"],
        "steps": [
            ("baseline", "Tetapkan baseline", "Catat berat, lingkar pinggang, langkah, dan gejala."),
            ("nutrition", "Defisit moderat", "Kurangi kalori secara bertahap tanpa diet ekstrem."),
            ("cardio", "Mulai cardio", "Mulai low-impact dan tambah durasi sesuai kemampuan."),
            ("strength", "Pertahankan otot", "Lakukan latihan kekuatan 2-3 kali per minggu."),
            ("review", "Tinjau mingguan", "Evaluasi tren 1-2 minggu, bukan perubahan harian."),
        ],
    },
}


def _goal(payload: dict[str, Any], bmi: float | None) -> str:
    requested = str(payload.get("goal") or "").strip().lower()
    if requested in SUPPORTED_GOALS:
        return requested
    profile_target = str(payload.get("exercise_target") or "").strip().lower()
    if profile_target in SUPPORTED_GOALS:
        return profile_target
    if bmi is not None and bmi < 18.5:
        return "gain_weight"
    if bmi is not None and bmi >= 25:
        return "lose_weight"
    return "gain_muscle"


def _step_text(goal: str, key: str, locale: str) -> tuple[str, str]:
    id_text = {
        "baseline": ("Tetapkan baseline", "Catat data awal sebelum memulai."),
        "nutrition": ("Atur nutrisi", "Ikuti target nutrisi yang tampil di halaman ini."),
        "strength": ("Latihan kekuatan", "Gunakan teknik yang benar dan tingkatkan bertahap."),
        "recovery": ("Pemulihan", "Tidur cukup dan beri jeda pemulihan."),
        "review": ("Tinjau progres", "Catat hasil dan evaluasi secara berkala."),
        "technique": ("Kuasai teknik", "Gunakan rentang gerak nyaman dan tempo terkontrol."),
        "progression": ("Progressive overload", "Tambah repetisi atau beban sedikit demi sedikit."),
        "protein": ("Cukupi protein", "Sebarkan asupan protein sepanjang hari."),
        "cardio": ("Mulai cardio", "Mulai low-impact dan tambah durasi sesuai kemampuan."),
    }
    en_text = {
        "baseline": ("Set a baseline", "Record your starting data before beginning."),
        "nutrition": ("Set nutrition", "Follow the nutrition targets shown on this page."),
        "strength": ("Strength training", "Use good technique and progress gradually."),
        "recovery": ("Recovery", "Sleep enough and allow recovery time."),
        "review": ("Review progress", "Log results and review them regularly."),
        "technique": ("Master technique", "Use a comfortable range of motion and controlled tempo."),
        "progression": ("Progressive overload", "Add repetitions or load a little at a time."),
        "protein": ("Meet protein target", "Spread protein intake throughout the day."),
        "cardio": ("Start cardio", "Start low-impact and add duration as tolerated."),
    }
    return (en_text if locale == "en" else id_text).get(
        key, (key.replace("_", " ").title(), "")
    )


def _step_instructions(goal: str, key: str, locale: str) -> list[str]:
    """Return actionable, bounded tutorial instructions for one plan point."""
    id_steps = {
        ("gain_weight", "baseline"): [
            "Catat berat badan pada waktu yang sama selama tiga hari.",
            "Ukur tinggi badan dan simpan tanggal pengukuran.",
            "Gunakan rata-rata mingguan sebagai baseline, bukan satu angka harian.",
        ],
        ("gain_weight", "nutrition"): [
            "Tambahkan sekitar 300 kalori dari makanan padat gizi sesuai target yang tersedia.",
            "Susun tiga makan utama dan satu sampai dua camilan terencana.",
            "Tinjau tren berat setelah tujuh hari sebelum mengubah porsi lagi.",
        ],
        ("gain_weight", "strength"): [
            "Pilih satu gerakan dorong, tarik, kaki, dan inti dari katalog Gym.",
            "Mulai dengan beban yang memungkinkan teknik stabil sepanjang set.",
            "Catat set, repetisi, dan beban pada workout yang benar-benar selesai.",
        ],
        ("gain_weight", "recovery"): [
            "Jadwalkan hari pemulihan setelah melatih kelompok otot yang sama.",
            "Tidur dan bangun pada jadwal yang konsisten.",
            "Kurangi intensitas bila nyeri menetap, pusing, atau performa turun tajam.",
        ],
        ("gain_weight", "review"): [
            "Bandingkan rata-rata berat minggu ini dengan minggu sebelumnya.",
            "Periksa kepatuhan makan dan sesi latihan dari data yang tercatat.",
            "Ubah satu variabel saja dan tinjau kembali minggu berikutnya.",
        ],
        ("gain_muscle", "baseline"): [
            "Catat beban, repetisi, dan kualitas teknik untuk setiap gerakan utama.",
            "Ambil ukuran atau foto progres dengan kondisi dan pencahayaan konsisten.",
            "Jangan menyimpulkan perubahan otot dari satu sesi saja.",
        ],
        ("gain_muscle", "technique"): [
            "Atur posisi awal, napas, dan rentang gerak sebelum menambah beban.",
            "Lakukan repetisi dengan tempo terkontrol tanpa mengorbankan postur.",
            "Hentikan set bila nyeri tajam atau teknik tidak lagi stabil.",
        ],
        ("gain_muscle", "progression"): [
            "Pertahankan beban sampai seluruh repetisi dapat dilakukan dengan teknik baik.",
            "Naikkan satu atau dua repetisi sebelum menambah beban kecil.",
            "Catat perubahan agar peningkatan dapat ditelusuri dari sesi nyata.",
        ],
        ("gain_muscle", "protein"): [
            "Gunakan target protein yang tersedia bila berat badan sudah tercatat.",
            "Sebarkan sumber protein pada makan utama, bukan hanya satu waktu.",
            "Pilih sumber makanan sesuai alergi, preferensi, dan kondisi kesehatan.",
        ],
        ("gain_muscle", "recovery"): [
            "Berikan setidaknya 48 jam sebelum melatih kelompok otot yang sama lagi.",
            "Pertahankan tidur dan asupan cairan yang konsisten.",
            "Jadwalkan deload atau kurangi volume bila kelelahan terus meningkat.",
        ],
        ("lose_weight", "baseline"): [
            "Catat berat, lingkar pinggang, langkah, dan gejala pada tanggal yang sama.",
            "Gunakan rata-rata mingguan untuk mengurangi pengaruh fluktuasi cairan.",
            "Simpan baseline sebelum mengubah makan atau volume latihan.",
        ],
        ("lose_weight", "nutrition"): [
            "Gunakan defisit moderat dari target yang dihitung, bukan diet ekstrem.",
            "Prioritaskan protein, sayur, serat, dan cairan yang dapat dipantau.",
            "Tinjau tren dua minggu sebelum mengurangi kalori kembali.",
        ],
        ("lose_weight", "cardio"): [
            "Mulai dari cardio low-impact dengan durasi yang dapat diselesaikan nyaman.",
            "Naikkan durasi atau frekuensi secara bertahap, bukan keduanya sekaligus.",
            "Berhenti dan cari bantuan bila muncul nyeri dada atau sesak berat.",
        ],
        ("lose_weight", "strength"): [
            "Lakukan latihan kekuatan dua sampai tiga kali per minggu sesuai kemampuan.",
            "Gunakan gerakan seluruh tubuh untuk mempertahankan massa otot.",
            "Catat sesi yang selesai dan pemulihan sebelum meningkatkan volume.",
        ],
        ("lose_weight", "review"): [
            "Bandingkan rata-rata berat dan lingkar pinggang antar minggu.",
            "Periksa data makan, langkah, cardio, dan latihan kekuatan.",
            "Pertahankan perubahan kecil yang dapat dilakukan secara konsisten.",
        ],
    }
    en_steps = {
        ("gain_weight", "baseline"): [
            "Record body weight at the same time for three days.",
            "Measure height and save the measurement date.",
            "Use a weekly average as the baseline, not one daily value.",
        ],
        ("gain_weight", "nutrition"): [
            "Add about 300 calories from nutrient-dense food when a target is available.",
            "Plan three main meals and one or two snacks.",
            "Review the seven-day weight trend before changing portions again.",
        ],
        ("gain_weight", "strength"): [
            "Choose one push, pull, leg, and core movement from the Gym catalog.",
            "Start with a load that allows stable technique for every set.",
            "Log sets, repetitions, and loads for workouts actually completed.",
        ],
        ("gain_weight", "recovery"): [
            "Schedule recovery after training the same muscle group.",
            "Keep sleep and wake times consistent.",
            "Reduce intensity if persistent pain, dizziness, or a sharp performance drop occurs.",
        ],
        ("gain_weight", "review"): [
            "Compare this week's average weight with last week's average.",
            "Check recorded nutrition and completed training sessions.",
            "Change one variable at a time and review again next week.",
        ],
        ("gain_muscle", "baseline"): [
            "Record load, repetitions, and technique quality for main movements.",
            "Take measurements or progress photos under consistent conditions.",
            "Do not infer muscle change from a single session.",
        ],
        ("gain_muscle", "technique"): [
            "Set your start position, breathing, and range of motion before adding load.",
            "Use controlled repetitions without sacrificing posture.",
            "Stop the set if sharp pain appears or technique becomes unstable.",
        ],
        ("gain_muscle", "progression"): [
            "Keep the load until all repetitions can be completed with good technique.",
            "Add one or two repetitions before adding a small amount of load.",
            "Log changes so progression is based on real completed sessions.",
        ],
        ("gain_muscle", "protein"): [
            "Use the available protein target when body weight is recorded.",
            "Spread protein sources across meals instead of one eating occasion.",
            "Choose foods that fit allergies, preferences, and health conditions.",
        ],
        ("gain_muscle", "recovery"): [
            "Allow at least 48 hours before training the same muscle group again.",
            "Keep sleep and fluid intake consistent.",
            "Reduce volume or schedule a deload when fatigue keeps increasing.",
        ],
        ("lose_weight", "baseline"): [
            "Record weight, waist, steps, and symptoms on the same date.",
            "Use a weekly average to reduce daily fluid fluctuation effects.",
            "Save the baseline before changing food intake or training volume.",
        ],
        ("lose_weight", "nutrition"): [
            "Use a moderate deficit from the calculated target, not an extreme diet.",
            "Prioritize protein, vegetables, fiber, and trackable fluids.",
            "Review the two-week trend before reducing calories again.",
        ],
        ("lose_weight", "cardio"): [
            "Start low-impact cardio at a duration you can complete comfortably.",
            "Increase duration or frequency gradually, not both at once.",
            "Stop and seek help for chest pain or severe breathlessness.",
        ],
        ("lose_weight", "strength"): [
            "Perform strength training two to three times weekly as tolerated.",
            "Use full-body movements to help preserve muscle mass.",
            "Log completed sessions and recovery before increasing volume.",
        ],
        ("lose_weight", "review"): [
            "Compare weekly average weight and waist measurements.",
            "Review food, steps, cardio, and strength-training data.",
            "Keep small changes that can be followed consistently.",
        ],
    }
    return (en_steps if locale == "en" else id_steps).get(
        (goal, key),
        [
            "Baca tujuan langkah sebelum memulai.",
            "Lakukan sesuai kemampuan dan catat hasil yang benar-benar terjadi.",
            "Berhenti bila ada gejala berbahaya dan tinjau kembali dengan tenaga kesehatan.",
        ],
    )


def build_goal_plan(
    payload: dict[str, Any],
    *,
    locale: str = "id",
    progress: dict[str, Any] | None = None,
) -> dict[str, Any]:
    locale = normalize_locale(locale)
    observation = parse_observation(payload)
    recommendation = recommend_goal(payload)
    supplied = set(observation.values.keys()) | set(observation.symptoms)
    health = screen_health(
        observation.to_dict(),
        supplied=supplied,
        locale=locale,
        profile={"profile": observation.profile},
        now=observation.observed_at or datetime.now(timezone.utc),
    )
    bmi = health.bmi
    goal = _goal(payload, bmi)
    content = _CONTENT[goal]
    height = observation.values.get("height_cm")
    weight = observation.values.get("body_weight_kg")
    complete = height is not None and weight is not None
    calorie_plan = health.calorie_plan or {}
    maintenance = int(calorie_plan.get("maintenance_calories", 0) or 0)
    if goal == "lose_weight":
        adjustment = -min(500, max(300, maintenance * 0.15)) if maintenance else -400
        calorie_target = max(1200, maintenance + int(adjustment)) if maintenance else None
        protein = round(float(weight) * 1.6) if weight else None
    elif goal == "gain_weight":
        adjustment = 300
        calorie_target = maintenance + adjustment if maintenance else None
        protein = round(float(weight) * 1.6) if weight else None
    else:
        adjustment = 250
        calorie_target = maintenance + adjustment if maintenance else None
        protein = round(float(weight) * 1.8) if weight else None
    water = min(4000, max(1500, round(float(weight) * 35))) if weight else None
    current = float(weight) if weight else None
    target = (
        current + (3 if goal == "gain_muscle" else 4)
        if current is not None and goal != "lose_weight"
        else current * 0.95 if current is not None else None
    )
    progress = progress or {}
    completed_steps = int(progress.get("completedSteps", 0) or 0)
    steps = []
    for index, (key, fallback_title, fallback_description) in enumerate(
        content["steps"], start=1
    ):
        title, description = _step_text(goal, key, locale)
        steps.append(
            {
                "id": f"{goal}-{key}",
                "order": index,
                "title": title or fallback_title,
                "description": description or fallback_description,
                "instructions": _step_instructions(goal, key, locale),
                "estimatedMinutes": 10,
                "route": f"/goals/{goal}/{key}",
                "completed": index <= completed_steps,
            }
        )
    safety = [
        message("plan_safety_stop", locale),
        message("plan_safety_gradual", locale),
    ]
    if goal == "lose_weight" and health.obesity_class == "class_iii":
        safety.append(message("plan_supervision_bmi40", locale))
    return {
        "goal": goal,
        "goalLabel": {
            "gain_weight": "Tambah berat badan" if locale == "id" else "Gain weight",
            "gain_muscle": "Tambah otot" if locale == "id" else "Gain muscle",
            "lose_weight": "Kurangi berat badan" if locale == "id" else "Lose weight",
        }[goal],
        "profileComplete": complete,
        "title": content["title"][locale],
        "summary": content["summary"][locale],
        "safetyNotices": safety,
        "steps": steps,
        "nutrition": {
            "calorieTarget": calorie_target,
            "calorieAdjustment": int(adjustment),
            "proteinTargetG": protein,
            "waterTargetMl": water,
            "guidance": [message("calorie_plan_note", locale)],
        },
        "training": {
            "category": content["category"],
            "planIds": content["plans"],
            "guidance": [message("rec_gym_recovery", locale)]
            if goal != "lose_weight"
            else [message("rec_fitness_mix", locale)],
        },
        "progress": {
            "currentWeightKg": current,
            "targetWeightKg": target,
            "completionPercent": float(progress.get("completionPercent", 0) or 0),
            "weeklyChangeKg": float(progress.get("weeklyChangeKg", 0) or 0),
            "completedSteps": completed_steps,
        },
        "confidence": (
            recommendation["confidence"]
            if recommendation["goal"] == goal
            else 0.82 if complete else 0.2
        ),
        "modelVersion": recommendation["modelVersion"],
        "ruleVersion": RULE_VERSION,
        "recommendation": recommendation,
        "limitations": [
            message("screening_only", locale),
            message("not_medical_device", locale),
        ],
    }
