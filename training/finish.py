import argparse
import json
from importlib.metadata import version
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature

from training.dataset import FEATURES, fingerprint
from training.experiments import metrics
from training.report import diagnostics, plt, save
from training.search import EXPERIMENT, dev_data
from training.train import PACKAGES, Forecast, dataset
from training.walk import fit, models, rank


def compare(records, leaders):
    results = pd.DataFrame(
        [{"label": r["label"], **r["stats"], **r["params"], "run_id": r["run_id"]} for r in records]
    )
    mlflow.log_text(results.to_csv(index=False, lineterminator="\n"), "comparison.csv")
    mlflow.log_dict({"results": records}, "results.json")
    fig, ax = plt.subplots(figsize=(11, 5))
    for row in leaders:
        df = pd.DataFrame(row["folds"])
        ax.plot(df.start, df.wape, marker="o", label=row["label"])
    ax.set(ylabel="WAPE, %", xlabel="Начало прогноза на 28 дней")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    save(fig, "periods.png")
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), layout="constrained")
    for ax, family in zip(axes, ("random-forest", "cat-full", "lightgbm"), strict=True):
        group = [r for r in records if r["family"] == family]
        if not group:
            ax.set_visible(False)
            continue
        selected = min(group, key=lambda r: r["stats"]["selection_score"])
        group.sort(key=lambda r: int(r["label"].rsplit("-", 1)[1]))
        ax.errorbar(
            [r["label"].rsplit("-", 1)[1] for r in group],
            [r["stats"]["wape"] for r in group],
            yerr=[r["stats"]["wape_std"] for r in group],
            fmt="o",
            capsize=4,
        )
        ax.set_title(
            family + "   " + ", ".join(f"{k}={v:.4g}" for k, v in selected["params"].items()),
            fontsize=10,
        )
        ax.set_ylabel("WAPE, %")
    axes[-1].set_xlabel("Номер варианта, 0 — исходные параметры")
    mlflow.log_figure(fig, "tuning.png")
    plt.close(fig)


def refit(record, name, dev, test, source):
    columns, base, defaults = models()[record["family"]]
    with mlflow.start_run(
        run_name="refit-" + record["label"], nested=True, tags={"selection_run": record["run_id"]}
    ):
        mlflow.log_input(source, context="training")
        mlflow.log_params({"family": record["family"], **defaults, **record["params"]})
        mlflow.log_metrics({"cv_" + k: v for k, v in record["stats"].items()})
        model = Forecast(columns, fit(base, record["params"], columns, dev))
        sample = dev[FEATURES].tail(3)
        example = model.predict(None, sample)
        info = mlflow.pyfunc.log_model(
            name="forecast",
            python_model=model,
            code_paths=["training"],
            input_example=sample,
            signature=infer_signature(sample, example),
            pip_requirements=[f"{pkg}=={version(pkg)}" for pkg in PACKAGES],
        )
        registered = mlflow.register_model(info.model_uri, name)
        uri = f"models:/{name}/{registered.version}"
        restored = mlflow.pyfunc.load_model(uri)
        np.testing.assert_allclose(restored.predict(sample), example)
        if test is not None:
            mlflow.log_input(dataset(test, "test"), context="test")
            predicted = restored.predict(test[FEATURES])
            final = metrics(test.target.to_numpy(), predicted)
            mlflow.log_metrics({"test_" + k: v for k, v in final.items()})
            diagnostics(test, predicted, "test")
            values = test.loc[test.sales_28.gt(20), FEATURES].iloc[0].to_dict()
            mlflow.log_dict(
                {k: int(v) if "price" not in k else v for k, v in values.items()}, "request.json"
            )
            print("test", final, flush=True)
        return registered.version


def finish(args):
    mlflow.set_tracking_uri(args.uri)
    mlflow.set_experiment(EXPERIMENT)
    client = mlflow.MlflowClient()
    state = json.loads(args.checkpoint.read_text(encoding="utf-8"))
    parent = client.get_run(state["run_id"])
    if parent.info.status == "RUNNING" or "best" in parent.data.params:
        raise ValueError("Active or finalized run")
    cfg = state["config"]
    ordered, leaders = rank(state["records"], cfg["folds"])
    if fingerprint(args.data) != state["sources"]:
        raise ValueError("Changed CSV files")
    dev, test = dev_data(args.data, cfg["windows"])
    source = dataset(dev, "development")
    if source.digest != state["digest"] or dev.start.max() >= test.start.min():
        raise ValueError("Changed dataset")
    winner, second = leaders[:2]
    with mlflow.start_run(run_id=state["run_id"]):
        compare(ordered, leaders)
        versions = {}
        for record, alias in ((second, "challenger"), (winner, "champion")):
            v = refit(record, args.name, dev, test if alias == "champion" else None, source)
            client.set_model_version_tag(args.name, v, "algorithm", record["label"])
            versions[alias] = v
        for alias, v in versions.items():
            client.set_registered_model_alias(args.name, alias, v)
        mlflow.log_params({"best": winner["label"], "runner_up": second["label"]})
        print(versions, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--uri", default="http://127.0.0.1:5000")
    parser.add_argument("--name", default="walmart-demand")
    finish(parser.parse_args())
