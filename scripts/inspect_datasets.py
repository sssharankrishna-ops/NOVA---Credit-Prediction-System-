"""Inspect Lending Club accepted and rejected loan datasets."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "accepted": ROOT / "accepted_2007_to_2018q4.csv" / "accepted_2007_to_2018Q4.csv",
    "rejected": ROOT / "rejected_2007_to_2018q4.csv" / "rejected_2007_to_2018Q4.csv",
}


def inspect_dataset(name: str, path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)

    header = pd.read_csv(path, nrows=0)
    columns = list(header.columns)

    row_count = 0
    missing = pd.Series(0, index=columns, dtype="int64")
    duplicate_count = 0
    numeric_columns: list[str] = []
    categorical_columns: list[str] = []
    dtypes: dict[str, str] = {}
    distributions: dict[str, dict[str, int | float | str]] = {}

    for chunk_number, chunk in enumerate(pd.read_csv(path, chunksize=100_000, low_memory=False)):
        row_count += len(chunk)

        if chunk_number == 0:
            dtypes = {column: str(dtype) for column, dtype in chunk.dtypes.items()}
            numeric_columns = list(chunk.select_dtypes(include="number").columns)
            categorical_columns = list(chunk.select_dtypes(exclude="number").columns)

            for column in ("loan_status", "purpose", "grade", "home_ownership", "verification_status"):
                if column in chunk.columns:
                    distributions[column] = {}

        missing = missing.add(chunk.isna().sum(), fill_value=0)

        for column in distributions:
            counts = chunk[column].value_counts(dropna=False)
            for value, count in counts.items():
                key = "<NA>" if pd.isna(value) else str(value)
                distributions[column][key] = int(distributions[column].get(key, 0) + int(count))

        duplicate_count += int(chunk.duplicated().sum())

        gc.collect()

    missing_percent = {
        column: round(float(missing[column] * 100 / row_count), 4)
        for column in columns
    }
    return {
        "name": name,
        "path": str(path),
        "rows": row_count,
        "columns": len(columns),
        "column_names": columns,
        "dtypes": dtypes,
        "missing_counts": {column: int(missing[column]) for column in columns},
        "missing_percent": missing_percent,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "distributions": distributions,
        "chunk_duplicate_rows": duplicate_count,
    }


def main() -> None:
    report = {}
    for name, path in DATASETS.items():
        print(f"Inspecting {name}: {path}")
        report[name] = inspect_dataset(name, path)

    output = ROOT / "data" / "inspection_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
