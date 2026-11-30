"""Generate basic portfolio and target visualizations from the accepted-loan dataset."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_pipeline import chronological_split, load_terminal_loans


def main() -> None:
    frame = load_terminal_loans(max_rows=300_000)
    split = chronological_split(frame)
    output = ROOT / "data" / "eda"
    output.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    sns.countplot(data=frame, x="target", ax=axes[0])
    axes[0].set_title("Binary Terminal Outcome")
    axes[0].set_xticks([0, 1], ["Paid", "Default"])
    sns.histplot(data=frame, x="loan_amnt", bins=40, ax=axes[1])
    axes[1].set_title("Loan Amount Distribution")
    sns.boxplot(data=frame, x="target", y="dti", ax=axes[2])
    axes[2].set_title("DTI by Outcome")
    axes[2].set_xticks([0, 1], ["Paid", "Default"])
    fig.tight_layout()
    fig.savefig(output / "target_and_financial_distributions.png", dpi=150)
    plt.close(fig)

    summary = {
        "rows": len(frame),
        "positive_class_count": int(frame["target"].sum()),
        "positive_class_rate": float(frame["target"].mean()),
        "train_rows": len(split.train),
        "validation_rows": len(split.validation),
        "test_rows": len(split.test),
        "train_period": [
            str(split.train["_issue_date"].min()),
            str(split.train["_issue_date"].max()),
        ],
        "validation_period": [
            str(split.validation["_issue_date"].min()),
            str(split.validation["_issue_date"].max()),
        ],
        "test_period": [
            str(split.test["_issue_date"].min()),
            str(split.test["_issue_date"].max()),
        ],
    }
    (output / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote EDA artifacts to {output}")


if __name__ == "__main__":
    main()
