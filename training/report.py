import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow


def save(fig, path):
    fig.tight_layout()
    mlflow.log_figure(fig, path)
    plt.close(fig)


def eda(train, daily):
    fig, (trend, weekday) = plt.subplots(2, 1, figsize=(10, 6))
    trend.plot(daily.date, daily.sales.rolling(28).mean(), color="#167064")
    trend.set_title("Продажи сети в день, среднее за 28 дней")
    means = daily.groupby("weekday", sort=False).sales.mean()
    weekday.bar(means.index, means.values, color="#3f6091")
    weekday.set_title("Средние продажи по дням недели")
    save(fig, "eda/calendar.png")
    fig, (store, scatter) = plt.subplots(1, 2, figsize=(11, 4))
    totals = train.groupby("store_id").target.sum().sort_values()
    store.barh(totals.index, totals.values / 1e6, color="#167064")
    store.set_xlabel("Продажи за обучающие окна, млн шт.")
    scatter.hexbin(
        np.log1p(train.sales_28),
        np.log1p(train.target),
        gridsize=42,
        bins="log",
        mincnt=1,
        cmap="viridis",
    )
    scatter.set(xlabel="Предыдущие 28 дней, log(1+x)", ylabel="Следующие 28 дней, log(1+x)")
    save(fig, "eda/stores.png")
    summary = {
        "zero_target_pct": float((train.target == 0).mean() * 100),
        "missing_last_price_pct": float((train.price == 0).mean() * 100),
        "sales_lag_correlation": float(train.sales_28.corr(train.target)),
        "sales_by_weekday": means.to_dict(),
        "store_totals": totals.to_dict(),
    }
    mlflow.log_dict(summary, "eda/summary.json")


def diagnostics(frame, predicted, split):
    errors = frame[["store_id", "item_id", "target"]].assign(prediction=predicted)
    errors["abs_error"] = abs(errors.target - predicted)
    mlflow.log_text(
        errors.nlargest(50, "abs_error").to_csv(index=False), f"{split}/largest_errors.csv"
    )
    grouped = errors.groupby("store_id")[["target", "abs_error"]].sum()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(grouped.index, 100 * grouped.abs_error / grouped.target, color="#3f6091")
    ax.set_xlabel("WAPE по магазинам, %")
    save(fig, f"{split}/wape.png")
