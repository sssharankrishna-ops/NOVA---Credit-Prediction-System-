"""Optional MLflow experiment tracking for recorded model metrics."""

from __future__ import annotations

import json
import os
from pathlib import Path

import mlflow
import joblib

from src.data_pipeline import dataset_fingerprint, load_terminal_loans


ROOT = Path(__file__).resolve().parents[1]


def log_selected_model_results() -> str:
    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        f"sqlite:///{(ROOT / 'data' / 'mlflow.db').as_posix()}",
    )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("nova-credit-risk")
    results = json.loads(
        (ROOT / "models" / "model_results.json").read_text(encoding="utf-8")
    )
    if "dataset_fingerprint" not in results:
        dataset_rows = sum(
            results[key]
            for key in ("training_rows", "validation_rows", "test_rows")
        )
        training_sample = load_terminal_loans(max_rows=dataset_rows)
        results["dataset_version"] = "accepted-loans-terminal-outcomes"
        results["dataset_rows"] = len(training_sample)
        results["dataset_fingerprint"] = dataset_fingerprint(training_sample)
        results["selected_model_version"] = "1.0.0"
        results["selected_model_training_seconds"] = results["validation_results"][
            results["selected_model"]
        ]["training_seconds"]
        results["total_training_seconds"] = sum(
            model_result["training_seconds"]
            for model_result in results["validation_results"].values()
        )
        (ROOT / "models" / "model_results.json").write_text(
            json.dumps(results, indent=2),
            encoding="utf-8",
        )
    model = joblib.load(ROOT / "models" / "selected_credit_model.joblib")
    estimator = model.named_steps["model"]
    with mlflow.start_run(run_name=f"selected-{results['selected_model']}") as run:
        mlflow.log_param("selected_model", results["selected_model"])
        mlflow.log_param("selected_model_version", results.get("selected_model_version", "1.0.0"))
        mlflow.log_param("dataset_version", results.get("dataset_version", "unknown"))
        mlflow.log_param("dataset_fingerprint_sha256", results.get("dataset_fingerprint", "unknown"))
        mlflow.log_param("dataset_rows", results.get("dataset_rows", 0))
        mlflow.log_param("training_rows", results["training_rows"])
        mlflow.log_param("validation_rows", results["validation_rows"])
        mlflow.log_param("test_rows", results["test_rows"])
        mlflow.log_param(
            "training_seconds",
            results.get("selected_model_training_seconds", 0.0),
        )
        mlflow.log_param("experiment_training_seconds", results.get("total_training_seconds", 0.0))
        mlflow.log_params(
            {
                f"model_{name}": str(value)[:500]
                for name, value in estimator.get_params(deep=False).items()
                if value is not None
            }
        )
        for model_name, validation_metrics in results.get("validation_results", {}).items():
            for metric_name, value in validation_metrics.items():
                if metric_name != "training_seconds":
                    mlflow.log_metric(
                        f"validation_{model_name}_{metric_name}",
                        float(value),
                    )
        for metric_name, value in results["test_metrics"].items():
            mlflow.log_metric(f"test_{metric_name}", float(value))
        mlflow.log_artifact(str(ROOT / "models" / "model_results.json"))
        mlflow.log_artifact(str(ROOT / "models" / "selected_credit_model.joblib"))
        for artifact in (
            ROOT / "models" / "model_evaluation.png",
            ROOT / "models" / "pytorch_results.json",
        ):
            if artifact.exists():
                mlflow.log_artifact(str(artifact))
        return run.info.run_id
