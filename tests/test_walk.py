import numpy as np
import pandas as pd
import pytest
from training.walk import evaluate, folds, models, rank


def panel():
    dates = pd.date_range("2025-01-01", periods=8, freq="28D").strftime("%Y-%m-%d")
    return pd.DataFrame({"start": dates.repeat(2), "target": np.arange(1, 17), "sales_28": 8})


def test_future_is_excluded():
    data = panel()
    splits = list(folds(data, 6))
    assert len(splits) == 6
    for i, (train, val) in enumerate(splits):
        assert len(train) == 4 + i * 2
        assert len(val) == 2
        assert pd.Timestamp(train.start.max()) + pd.Timedelta(days=28) == pd.Timestamp(
            val.start.min()
        )
    assert len(pd.concat([val for _, val in splits]).index.unique()) == 12


def test_overlapping_or_missing_windows():
    frame = panel()
    with pytest.raises(ValueError):
        list(folds(frame, 8))
    frame.loc[2:3, "start"] = "2025-01-02"
    with pytest.raises(ValueError):
        list(folds(frame, 6))


def test_budget_and_baseline():
    splits = list(folds(panel(), 6))
    base = models()["baseline"]
    reports = []

    def record(step, score):
        reports.append(step)

    assert evaluate(splits, base, {}, 0, record) is None
    assert reports == []
    scores = evaluate(splits, base, {}, np.inf, record)
    assert reports == list(range(6))
    assert scores[0]["mae"] == pytest.approx(2.5)


def test_select_complete_stable_runs():
    def row(family, *errors):
        return {"family": family, "folds": [{"mae": 1, "rmse": 1, "wape": w} for w in errors]}

    records = [row("a", 10, 30), row("b", 21, 21), row("b", 22, 22), row("c", 1)]
    ordered, leaders = rank(records, 2)
    assert len(ordered) == 3
    assert [r["family"] for r in leaders] == ["b", "a"]
    assert leaders[1]["stats"]["selection_score"] == 22.5
    with pytest.raises(ValueError):
        rank(records[1:], 2)
