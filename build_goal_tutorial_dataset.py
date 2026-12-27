"""Build a de-identified tutorial contract dataset for the three goal flows.

This dataset validates content coverage and route stability. It is not a
user-results dataset and must not be used to fabricate personal measurements.
"""

import argparse
import json
from pathlib import Path

from src.domain.goal_plans import SUPPORTED_GOALS, build_goal_plan


def build_dataset(locale: str = "id") -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for goal in SUPPORTED_GOALS:
        plan = build_goal_plan({"goal": goal}, locale=locale)
        for step in plan["steps"]:
            rows.append(
                {
                    "goal": goal,
                    "step_key": str(step["id"]).removeprefix(f"{goal}-"),
                    "order": step["order"],
                    "route": step["route"],
                    "title": step["title"],
                    "description": step["description"],
                    "instructions": step["instructions"],
                    "estimated_minutes": step["estimatedMinutes"],
                    "source": "goal_plan_rules",
                    "contains_user_measurements": False,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--locale", choices=("id", "en"), default="id")
    parser.add_argument(
        "--output", default="data/goal_tutorial_dataset.json"
    )
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(build_dataset(args.locale), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {len(build_dataset(args.locale))} tutorial rows to {output}")


if __name__ == "__main__":
    main()
