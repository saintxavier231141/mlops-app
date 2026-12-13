import numpy as np
import pytest
from training.dataset import sales_features
from training.experiments import metrics


def test_metrics():
    values = metrics(np.array([100, 200, 50]), np.array([110, 180, 70]))
    assert values["wape"] == pytest.approx(100 * 50 / 350)
    assert values["mae"] == pytest.approx(50 / 3)
    assert values["rmse"] == pytest.approx(300**0.5)
    with pytest.raises(ValueError):
        metrics(np.zeros(2), np.ones(2))


def test_history_stops_at_cutoff():
    values = np.ones((1, 420))
    values[:, 392:] = 9999
    values[:, 28:56] = 2
    features = sales_features(values, 392)
    assert features["sales_7"][0] == 7
    assert features["sales_28"][0] == 28
    assert features["previous_28"][0] == 28
    assert features["sales_84"][0] == 84
    assert features["year_ago_28"][0] == 56
