import argparse
import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from training.dataset import FEATURES, HORIZON, SOURCE, fingerprint, prepare
from training.experiments import candidates, metrics
from training.report import diagnostics, eda

PACKAGES = ["mlflow", "numpy", "pandas", "scikit-learn", "catboost", "lightgbm"]


class Forecast(mlflow.pyfunc.PythonModel):
    def __init__(self, columns, model):
        self.columns = columns
        self.model = model

    def predict(self, context, model_input, params=None):
        data = model_input[self.columns]
        if self.model is None:
            return data["sales_28"].to_numpy()
        return np.maximum(self.model.predict(data), 0)


def dataset(frame, split):
    digest = sha256(pd.util.hash_pandas_object(frame, index=False).values.tobytes()).hexdigest()
    return mlflow.data.from_pandas(
        frame,
        source=SOURCE,
        targets="target",
        name=f"m5-{split}",
        digest=digest[:32],
    )


def train(args):
    mlflow.set_tracking_uri(args.uri)
    mlflow.set_experiment("M5 demand 28d")
    client = MlflowClient()
    hashes = fingerprint(args.data)
    train, val, test, daily = prepare(args.data, args.windows)
    for frame in (train, val, test):
        frame[FEATURES] = frame[FEATURES].astype(float)
    inputs = [dataset(train, "train"), dataset(val, "validation")]
    with mlflow.start_run(run_name="eda") as analysis:
        mlflow.log_input(inputs[0], context="training")
        mlflow.log_dict(hashes, "sources.json")
        eda(train, daily)
    scores = []
    best = None
    for name, columns, model, params in candidates():
        with mlflow.start_run(run_name=name, tags={"eda_run": analysis.info.run_id}) as run:
            mlflow.log_input(inputs[0], context="training")
            mlflow.log_input(inputs[1], context="validation")
            mlflow.log_params(
                {
                    **params,
                    "features": ",".join(columns),
                    "horizon": HORIZON,
                    "windows": args.windows,
                    "train_end": str(daily.date.iloc[-1].date()),
                    "val_start": val.start.iloc[0],
                    "test_start": test.start.iloc[0],
                }
            )
            if model is not None:
                model.fit(train[columns], train.target)
            predictor = Forecast(columns, model)
            predicted = predictor.predict(None, val[FEATURES])
            score = metrics(val.target.to_numpy(), predicted)
            mlflow.log_metrics(score)
            diagnostics(val, predicted, "validation")
            example = val[FEATURES].head(3)
            info = mlflow.pyfunc.log_model(
                name="forecast",
                python_model=predictor,
                signature=infer_signature(example, predicted[:3]),
                pip_requirements=[f"{pkg}=={version(pkg)}" for pkg in PACKAGES],
            )
            row = {"name": name, **score, "uri": info.model_uri, "run_id": run.info.run_id}
            print(json.dumps(row), flush=True)
            scores.append(row)
            if best is None or score["wape"] < best[0]:
                best = (score["wape"], predictor)
    scores.sort(key=lambda result: result["wape"])
    winner, second = scores[:2]
    with mlflow.start_run(run_id=winner["run_id"]):
        mlflow.log_input(dataset(test, "test"), context="test")
        predictions = best[1].predict(None, test[FEATURES])
        final = metrics(test.target.to_numpy(), predictions)
        mlflow.log_metrics({f"test_{key}": v for key, v in final.items()})
        mlflow.log_text(pd.DataFrame(scores).to_csv(index=False), "comparison.csv")
        diagnostics(test, predictions, "test")
        sample = test.loc[test.sales_28.gt(20), FEATURES].iloc[0].to_dict()
        mlflow.log_dict(
            {k: int(v) if "price" not in k else v for k, v in sample.items()}, "request.json"
        )
    for record, alias in [(second, "challenger"), (winner, "champion")]:
        registered = mlflow.register_model(record["uri"], args.name)
        client.set_model_version_tag(args.name, registered.version, "algorithm", record["name"])
        client.set_registered_model_alias(args.name, alias, registered.version)
        print(alias, record["name"], registered.version, flush=True)
    print("test", final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--windows", type=int, default=24)
    parser.add_argument("--name", default="walmart-demand")
    parser.add_argument("--uri", default="http://127.0.0.1:5000")
    train(parser.parse_args())
