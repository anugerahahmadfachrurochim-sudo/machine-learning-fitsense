from build_goal_tutorial_dataset import build_dataset


def test_tutorial_dataset_covers_all_goal_points_without_user_results() -> None:
    rows = build_dataset("id")

    assert len(rows) == 15
    assert {row["goal"] for row in rows} == {
        "gain_weight",
        "gain_muscle",
        "lose_weight",
    }
    assert all(row["contains_user_measurements"] is False for row in rows)
    assert all(len(row["instructions"]) >= 3 for row in rows)
    assert all(str(row["route"]).startswith("/goals/") for row in rows)
