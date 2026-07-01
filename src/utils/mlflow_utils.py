"""Thin wrapper around MLflow so training scripts don't repeat boilerplate."""
import os
import mlflow


def init_mlflow(experiment_name: str) -> None:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def log_config(config: dict) -> None:
    """Flatten a nested config dict and log every leaf as an MLflow param."""
    def _flatten(d, prefix=""):
        flat = {}
        for k, v in d.items():
            key = f"{prefix}{k}"
            if isinstance(v, dict):
                flat.update(_flatten(v, prefix=f"{key}."))
            else:
                flat[key] = v
        return flat

    for k, v in _flatten(config).items():
        mlflow.log_param(k, v)
