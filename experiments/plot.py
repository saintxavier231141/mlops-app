import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path(__file__).parent
modes = [
    ("unlimited", "Без ограничений", "#9d3e64"),
    ("prefetch", "Только prefetch", "#d27a06"),
    ("bounded", "Лимит 30, один воркер", "#2665ae"),
    ("double", "Лимит 30, два воркера", "#008372"),
]


def rate(data, key):
    values = []
    for i, row in enumerate(data):
        prev = data[max(0, i - 4)]
        dt = row["t"] - prev["t"]
        values.append((row[key] - prev[key]) / dt if dt else 0)
    return values


def plot():
    fig, axes = plt.subplots(3, 2, figsize=(12, 9.5), sharex=True)
    titles = [
        "Готовы к выдаче, задач",
        "Среднее время до результата, с",
        "Публикации, задач/с",
        "Готовые прогнозы, задач/с",
        "RSS источника, МиБ",
        "Суммарный RSS воркеров, МиБ",
    ]
    for mode, name, color in modes:
        rows = json.loads((folder / f"{mode}.json").read_text())["samples"]
        times = [r["t"] for r in rows]
        for ax, key in zip(
            axes.flat, ("ready", "mean_s", "sent", "done", "source_mb", "worker_mb"), strict=True
        ):
            values = rate(rows, key) if key in ("sent", "done") else [r[key] for r in rows]
            ax.plot(times, values, label=name, color=color, linewidth=1.9, alpha=0.87)
        if mode in ("bounded", "double"):
            steady = [r for r in rows if 50 <= r["sent"] <= 175]
            a, b = steady[0], steady[-1]
            print(
                mode, a["t"], b["t"], [(b[k] - a[k]) / (b["t"] - a["t"]) for k in ("sent", "done")]
            )
    for ax, title in zip(axes.flat, titles, strict=True):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", color="#162943")
        ax.set_ylim(bottom=0)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(length=0, pad=5, colors="#42546a")
    axes[1, 0].set_yscale("symlog", linthresh=30)
    axes[1, 0].set_yticks([0, 10, 20, 30, 100, 300], labels=["0", "10", "20", "30", "100", "300"])
    for ax in axes[-1]:
        ax.set_xlabel("Время с запуска источника, с")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.2, w_pad=3)
    fig.savefig(folder / "load.png", dpi=135)


if __name__ == "__main__":
    plot()
