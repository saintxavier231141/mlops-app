import argparse
import json
from pathlib import Path
from time import monotonic

import mlflow
import optuna
import pandas as pd

from training.dataset import FEATURES, HORIZON, fingerprint, prepare
from training.train import dataset
from training.walk import FAMILIES, evaluate, folds, models, suggest, summary

EXPERIMENT = "M5 walk-forward 28d"


def dev_data(root, windows):
    train, val, test, _ = prepare(root, windows)
    dev = pd.concat([train, val], ignore_index=True)
    dev[FEATURES] = dev[FEATURES].astype(float)
    test[FEATURES] = test[FEATURES].astype(float)
    return dev, test


def search(args):
    started = monotonic()
    deadline = started + args.minutes * 60
    mlflow.set_tracking_uri(args.uri)
    mlflow.set_experiment(EXPERIMENT)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dev, _ = dev_data(args.data, args.windows)
    splits = list(folds(dev, args.folds))
    source = dataset(dev, "development")
    specs = models()
    studies = {
        k: optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=3))
        for k in FAMILIES
    }
    previous = {}
    if args.resume:
        previous = json.loads(args.resume.read_text(encoding="utf-8"))
        if (
            previous["digest"] != source.digest
            or previous["sources"] != fingerprint(args.data)
            or previous["config"]["folds"] != args.folds
        ):
            raise ValueError("Incompatible checkpoint")
        status = mlflow.get_run(previous["run_id"])
        if status.info.status == "RUNNING" or "best" in status.data.params:
            raise ValueError("Active or finalized run")
    records = previous.get("records", [])
    done = {r["label"]: r for r in records}
    with mlflow.start_run(run_id=previous.get("run_id"), run_name="walk-forward") as root:
        run_id = root.info.run_id
        output = args.data.parent / "backtests" / f"{run_id}.json"
        output.parent.mkdir(exist_ok=True, parents=True)
        config = {
            "windows": args.windows,
            "folds": args.folds,
            "minutes": args.minutes,
            "trials": args.trials,
            "horizon": HORIZON,
            "std_weight": 0.25,
        }
        checkpoint = {
            "run_id": run_id,
            "config": config,
            "sources": fingerprint(args.data),
            "digest": source.digest,
            "records": records,
        }
        print(output, flush=True)
        if not previous:
            mlflow.log_params(config)
            mlflow.log_input(source, context="development")
            mlflow.log_dict(checkpoint["sources"], "sources.json")
        else:
            mlflow.set_tags({"updated_trials": args.trials, "extra_minutes": args.minutes})
        for number in range(args.trials + 1):
            names = list(specs) if number == 0 else FAMILIES
            for name in names:
                if monotonic() >= deadline:
                    return output
                trial = studies[name].ask() if number else None
                params = suggest(trial, name) if trial else {}
                label = f"{name}-{number}"
                if label in done:
                    old = done[label]
                    if params != old["params"]:
                        raise ValueError("Changed sampler")
                    if trial:
                        studies[name].tell(trial, old["stats"]["selection_score"])
                    continue
                with mlflow.start_run(run_name=label, nested=True) as child:
                    mlflow.log_input(source, context="development")
                    mlflow.log_params({"family": name, "trial": number, **specs[name][2], **params})

                    def report(i, score, label=label):
                        mlflow.log_metrics({"fold_" + k: v for k, v in score.items()}, step=i + 1)
                        print(
                            label,
                            i + 1,
                            round(score["wape"], 3),
                            round(monotonic() - started),
                            flush=True,
                        )

                    results = evaluate(splits, specs[name], params, deadline, report)
                    if results is None:
                        mlflow.set_tag("incomplete", "timeout")
                        return output
                    stats = summary(results)
                    if trial:
                        studies[name].tell(trial, stats["selection_score"])
                    mlflow.log_metrics(stats)
                    mlflow.log_dict({"folds": results}, "folds.json")
                    records.append(
                        {
                            "label": label,
                            "family": name,
                            "params": params,
                            "stats": stats,
                            "folds": results,
                            "run_id": child.info.run_id,
                        }
                    )
                    temp = output.with_suffix(".tmp")
                    temp.write_text(json.dumps(checkpoint, indent=2), encoding="utf-8")
                    temp.replace(output)
                    print(label, stats, flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--uri", default="http://127.0.0.1:5000")
    parser.add_argument("--windows", type=int, default=24)
    parser.add_argument("--folds", type=int, default=6)
    parser.add_argument("--trials", type=int, default=18)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--minutes", type=float, default=48)
    args = parser.parse_args()
    print(search(args))
