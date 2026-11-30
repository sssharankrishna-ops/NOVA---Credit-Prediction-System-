"""Generate SHAP explanations for the selected tree model."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap

from src.data_pipeline import load_terminal_loans, chronological_split, split_features


ROOT = Path(__file__).resolve().parents[1]


def generate_shap_artifacts(max_rows: int = 300_000) -> dict:
    model = joblib.load(ROOT / "models" / "selected_credit_model.joblib")
    frame = load_terminal_loans(max_rows=max_rows)
    split = chronological_split(frame)
    _, _, _, _, x_test, y_test = split_features(split)
    sample = x_test.head(1000).copy()

    preprocessor = model.named_steps["preprocessor"]
    tree_model = model.named_steps["model"]
    transformed = preprocessor.transform(sample)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    feature_names = preprocessor.get_feature_names_out()
    explainer = shap.TreeExplainer(tree_model)
    shap_values = explainer.shap_values(transformed)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(
        shap_values,
        features=transformed,
        feature_names=feature_names,
        show=False,
        max_display=20,
    )
    fig.tight_layout()
    fig.savefig(ROOT / "models" / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    mean_impacts = pd.Series(
        abs(shap_values).mean(axis=0),
        index=feature_names,
    ).sort_values(ascending=False)
    output = {
        "feature_names": mean_impacts.index.tolist(),
        "mean_absolute_shap": mean_impacts.round(8).tolist(),
        "sample_rows": len(sample),
    }
    (ROOT / "models" / "shap_results.json").write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )
    return output


def explain_application(model, features: pd.DataFrame, top_k: int = 5) -> list[dict[str, object]]:
    """Return local SHAP factors for the exact pipeline prediction input."""
    preprocessor = model.named_steps["preprocessor"]
    tree_model = model.named_steps["model"]
    transformed = preprocessor.transform(features)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    explainer = shap.TreeExplainer(tree_model)
    values = explainer.shap_values(transformed)
    if isinstance(values, list):
        values = values[1]
    contribution_values = values[0]
    names = preprocessor.get_feature_names_out()
    ordered = sorted(
        range(len(contribution_values)),
        key=lambda index: abs(float(contribution_values[index])),
        reverse=True,
    )
    factors = []
    for index in ordered[:top_k]:
        name = str(names[index]).replace("numeric__", "").replace("categorical__", "")
        factors.append(
            {
                "feature": name.replace("_", " "),
                "shap_value": float(contribution_values[index]),
            }
        )
    return factors


if __name__ == "__main__":
    print(json.dumps(generate_shap_artifacts(), indent=2))
