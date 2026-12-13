from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

HORIZON = 28
SOURCE = "https://www.kaggle.com/competitions/m5-forecasting-accuracy/data"
FILES = ["sales_train_evaluation.csv", "calendar.csv", "sell_prices.csv"]
HISTORY = ["sales_7", "sales_28", "previous_28", "sales_84", "active_days_28"]
SEASON = ["year_ago_28", "month", "event_days", "snap_days"]
PRICES = ["price", "previous_price"]
FEATURES = HISTORY + SEASON + PRICES


def fingerprint(root: Path) -> dict:
    return {name: sha256((root / name).read_bytes()).hexdigest() for name in FILES}


def sales_features(values, start):
    recent = values[:, start - HORIZON : start]
    return {
        "sales_7": recent[:, -7:].sum(axis=1),
        "sales_28": recent.sum(axis=1),
        "previous_28": values[:, start - 56 : start - 28].sum(axis=1),
        "sales_84": values[:, start - 84 : start].sum(axis=1),
        "active_days_28": np.count_nonzero(recent, axis=1),
        "year_ago_28": values[:, start - 364 : start - 336].sum(axis=1),
    }


def prepare(root: Path, windows: int = 24):
    calendar = pd.read_csv(root / FILES[1], parse_dates=["date"])
    columns = pd.read_csv(root / FILES[0], nrows=0).columns
    days = [c for c in columns if c.startswith("d_")]
    if windows < 4 or len(days) - windows * HORIZON < 364:
        raise ValueError("Недостаточно данных для выбранного числа окон")
    calendar = calendar.set_index("d").loc[days].reset_index()
    sales = pd.read_csv(root / FILES[0], dtype=dict.fromkeys(days, "int32"))
    values = sales[days].to_numpy()
    keys = ["store_id", "item_id"]
    ids = sales[[*keys, "state_id", "cat_id"]]
    starts = list(range(len(days) - windows * HORIZON, len(days), HORIZON))
    weeks = calendar["wm_yr_wk"]
    used = {weeks[i - lag] for i in starts for lag in (1, 29)}
    prices = pd.concat(
        chunk[chunk.wm_yr_wk.isin(used)]
        for chunk in pd.read_csv(root / FILES[2], chunksize=300_000)
    )
    price = prices.pivot(index=keys, columns="wm_yr_wk", values="sell_price")
    price = price.reindex(pd.MultiIndex.from_frame(ids[keys]))
    frames = []
    for i in starts:
        future = calendar.iloc[i : i + HORIZON]
        snap = {state: future[f"snap_{state}"].sum() for state in ids.state_id.unique()}
        frame = ids.assign(
            start=future.date.iloc[0].date().isoformat(),
            **sales_features(values, i),
            month=future.month.iloc[0],
            event_days=future.event_name_1.count(),
            snap_days=ids.state_id.map(snap),
            price=price[weeks[i - 1]].fillna(0).to_numpy(),
            previous_price=price[weeks[i - 29]].fillna(0).to_numpy(),
            target=values[:, i : i + HORIZON].sum(axis=1),
        )
        frames.append(frame)
    train = pd.concat(frames[:-2], ignore_index=True)
    daily = calendar.iloc[: starts[-2]][["date", "weekday"]].copy()
    daily["sales"] = values[:, : starts[-2]].sum(axis=0)
    return train, frames[-2], frames[-1], daily
