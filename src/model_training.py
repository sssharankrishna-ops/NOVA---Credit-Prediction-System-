"""Train and compare leakage-safe traditional credit-risk classifiers."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.data_pipeline import (
    chronological_split,
    dataset_fingerprint,
    load_terminal_loans,
    make_preprocessor,
    split_features,
)


ROOT = Path(__file__).resolve().parents[1]


def metrics(y_true: pd.Series, probability: object) -> dict[str, float]:
    prediction = (probability >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, prediction).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "pr_auc": float(average_precision_score(y_true, probability)),
    }


def main(max_rows: int = 300_000) -> None:
    experiment_start = time.perf_counter()
    frame = load_terminal_loans(max_rows=max_rows)
    sample_hash = dataset_fingerprint(frame)
    split = chronological_split(frame)
    x_train, y_train, x_validation, y_validation, x_test, y_test = split_features(split)
    positive_rate = float(y_train.mean())
    scale_pos_weight = (1 - positive_rate) / positive_rate

    models = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=500, solver="lbfgs"
        ),
        "decision_tree": DecisionTreeClassifier(
            class_weight="balanced", max_depth=10, min_samples_leaf=50, random_state=42
        ),
        "random_forest": RandomForestClassifier(
            class_weight="balanced_subsample",
            n_estimators=80,
            max_depth=12,
            min_samples_leaf=20,
            n_jobs=-1,
            random_state=42,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.08,
            max_depth=3,
            random_state=42,
        ),
        "xgboost": XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=42,
        ),
    }

    results = {}
    trained = {}
    output = ROOT / "models"
    output.mkdir(parents=True, exist_ok=True)

    for name, model in models.items():
        start = time.perf_counter()
        pipeline = Pipeline(
            [
                ("preprocessor", make_preprocessor(frame)),
                ("model", model),
            ]
        )
        pipeline.fit(x_train, y_train)
        probability = pipeline.predict_proba(x_validation)[:, 1]
        result = metrics(y_validation, probability)
        result["training_seconds"] = round(time.perf_counter() - start, 3)
        results[name] = result
        trained[name] = pipeline
        print(name, json.dumps(result, sort_keys=True))

    selected_name = max(results, key=lambda name: results[name]["pr_auc"])
    selected = trained[selected_name]
    test_probability = selected.predict_proba(x_test)[:, 1]
    test_metrics = metrics(y_test, test_probability)

    joblib.dump(selected, output / "selected_credit_model.joblib")
    (output / "model_results.json").write_text(
        json.dumps(
            {
                "dataset_version": "accepted-loans-terminal-outcomes",
                "dataset_fingerprint": sample_hash,
                "dataset_rows": len(frame),
                "training_rows": len(x_train),
                "validation_rows": len(x_validation),
                "test_rows": len(x_test),
                "total_training_seconds": round(time.perf_counter() - experiment_start, 3),
                "positive_class_rate": positive_rate,
                "validation_results": results,
                "selected_model": selected_name,
                "selected_model_version": "1.0.0",
                "selected_model_training_seconds": results[selected_name]["training_seconds"],
                "test_metrics": test_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for name, pipeline in trained.items():
        probability = pipeline.predict_proba(x_validation)[:, 1]
        fpr, tpr, _ = roc_curve(y_validation, probability)
        axes[0].plot(fpr, tpr, label=name)
        precision, recall, _ = precision_recall_curve(y_validation, probability)
        axes[1].plot(recall, precision, label=name)
    axes[0].plot([0, 1], [0, 1], "k--")
    axes[0].set(title="ROC Curves", xlabel="False Positive Rate", ylabel="True Positive Rate")
    axes[0].legend(fontsize=8)
    axes[1].set(title="Precision-Recall Curves", xlabel="Recall", ylabel="Precision")
    axes[1].legend(fontsize=8)

    probability_true, probability_predicted = calibration_curve(y_test, test_probability, n_bins=10)
    axes[2].plot(probability_predicted, probability_true, marker="o", label=selected_name)
    axes[2].plot([0, 1], [0, 1], "k--")
    axes[2].set(title="Calibration", xlabel="Predicted Probability", ylabel="Observed Frequency")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "model_evaluation.png", dpi=150)
    plt.close(fig)
    print("Selected:", selected_name)
    print("Test:", json.dumps(test_metrics, sort_keys=True))

    from src.mlflow_tracking import log_selected_model_results

    print("MLflow run:", log_selected_model_results())


if __name__ == "__main__":
    main()
