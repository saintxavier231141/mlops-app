from time import monotonic

import numpy as np
from sklearn.base import clone

from training.dataset import HORIZON
from training.experiments import candidates, metrics

FAMILIES = ("random-forest", "cat-full", "lightgbm")


def folds(frame, count):
    dates = frame.start.drop_duplicates().to_numpy(dtype="datetime64[D]")
    if count < 2 or count >= len(dates) or np.any(np.diff(dates).astype(int) < HORIZON):
        raise ValueError("Invalid folds")
    sizes = frame.groupby("start", sort=False).size().to_numpy()
    if not frame.start.is_monotonic_increasing:
        raise ValueError("Unsorted dates")
    ends = sizes.cumsum()
    for start, end in zip(ends[-count - 1 : -1], ends[-count:], strict=True):
        yield frame.iloc[:start], frame.iloc[start:end]


def models():
    return {
        name: (columns, model, params)
        for name, columns, model, params in candidates()
        if name in (*FAMILIES, "baseline", "linear")
    }


def suggest(trial, name):
    if name == "random-forest":
        return dict(
            n_estimators=trial.suggest_int("n_estimators", 24, 56, step=8),
            max_depth=trial.suggest_int("max_depth", 9, 16),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 3, 24),
            max_samples=trial.suggest_float("max_samples", 0.15, 0.35, step=0.05),
        )
    if name == "cat-full":
        return dict(
            iterations=trial.suggest_int("iterations", 120, 240, step=40),
            learning_rate=trial.suggest_float("learning_rate", 0.04, 0.15, log=True),
            depth=trial.suggest_int("depth", 4, 7),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1, 10, log=True),
        )
    if name == "lightgbm":
        return dict(
            n_estimators=trial.suggest_int("n_estimators", 120, 280, step=40),
            learning_rate=trial.suggest_float("learning_rate", 0.03, 0.12, log=True),
            num_leaves=trial.suggest_categorical("num_leaves", [15, 31, 47, 63]),
            min_child_samples=trial.suggest_int("min_child_samples", 20, 160, step=10),
        )
    raise ValueError(name)


def fit(base, params, columns, train):
    if base is None:
        return None
    return clone(base).set_params(**params).fit(train[columns], train.target)


def evaluate(splits, spec, params, deadline, report):
    columns, base, _ = spec
    results = []
    for i, (train, val) in enumerate(splits):
        if monotonic() >= deadline:
            return None
        started = monotonic()
        model = fit(base, params, columns, train)
        pred = val.sales_28.to_numpy() if model is None else model.predict(val[columns])
        score = metrics(val.target.to_numpy(), np.maximum(pred, 0))
        report(i, score)
        results.append(
            {
                "start": val.start.iloc[0],
                "last_train_start": train.start.iloc[-1],
                "rows": len(train),
                "seconds": monotonic() - started,
                **score,
            }
        )
    return results


def summary(results):
    errors = np.array([r["wape"] for r in results])
    stats = {k: float(np.mean([r[k] for r in results])) for k in ("wape", "mae", "rmse")}
    stats["wape_std"] = float(errors.std())
    stats["wape_max"] = float(errors.max())
    stats["selection_score"] = stats["wape"] + 0.25 * stats["wape_std"]
    return stats


def rank(records, n):
    ordered = []
    for row in records:
        if len(row["folds"]) == n:
            ordered.append({**row, "stats": summary(row["folds"])})
    ordered.sort(key=lambda r: r["stats"]["selection_score"])
    leaders = {}
    for row in ordered:
        leaders.setdefault(row["family"], row)
    if len(leaders) < 2:
        raise ValueError("Not enough complete runs")
    return ordered, list(leaders.values())
