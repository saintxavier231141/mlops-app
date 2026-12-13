import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from training.dataset import FEATURES, HISTORY, SEASON


def candidates():
    yield "baseline", ["sales_28"], None, {}
    yield "linear", FEATURES, LinearRegression(), {}
    rf = dict(
        n_estimators=40,
        max_depth=12,
        min_samples_leaf=8,
        max_samples=0.25,
        random_state=42,
        n_jobs=3,
    )
    yield "random-forest", FEATURES, RandomForestRegressor(**rf), rf
    for name, columns, depth, rounds in [
        ("cat-history", HISTORY, 6, 160),
        ("cat-calendar", HISTORY + SEASON, 6, 160),
        ("cat-full", FEATURES, 6, 160),
        ("cat-deep", FEATURES, 8, 240),
    ]:
        params = dict(
            iterations=rounds,
            learning_rate=0.08,
            depth=depth,
            loss_function="MAE",
            random_seed=42,
            thread_count=3,
            allow_writing_files=False,
            verbose=False,
        )
        yield name, columns, CatBoostRegressor(**params), params
    lgb = dict(
        n_estimators=200,
        learning_rate=0.06,
        num_leaves=31,
        objective="regression_l1",
        n_jobs=3,
        random_state=42,
        verbosity=-1,
    )
    yield "lightgbm", FEATURES, LGBMRegressor(**lgb), lgb


def metrics(actual, forecast):
    error = np.asarray(forecast, dtype=float) - np.asarray(actual, dtype=float)
    total = np.abs(actual).sum()
    if not total:
        raise ValueError("WAPE не определена при нулевых суммарных продажах")
    return {
        "mae": float(abs(error).mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "wape": float(100 * abs(error).sum() / total),
    }
