"""Leakage-safe loading and preparation for Lending Club accepted loans."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ACCEPTED_PATH = (
    ROOT / "accepted_2007_to_2018q4.csv" / "accepted_2007_to_2018Q4.csv"
)

APPLICATION_FEATURES = [
    "loan_amnt",
    "term",
    "int_rate",
    "installment",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "issue_d",
    "purpose",
    "addr_state",
    "dti",
    "delinq_2yrs",
    "earliest_cr_line",
    "fico_range_low",
    "fico_range_high",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
]

GOOD_STATUSES = {
    "Fully Paid",
    "Does not meet the credit policy. Status:Fully Paid",
}
BAD_STATUSES = {
    "Charged Off",
    "Default",
    "Does not meet the credit policy. Status:Charged Off",
}


@dataclass(frozen=True)
class SplitData:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def derive_target(status: pd.Series) -> pd.Series:
    """Map terminal loan statuses to a binary target."""
    return status.map({**{value: 0 for value in GOOD_STATUSES}, **{value: 1 for value in BAD_STATUSES}})


def dataset_fingerprint(frame: pd.DataFrame) -> str:
    """Return a stable SHA-256 fingerprint for the prepared modeling sample."""
    row_hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()
    return hashlib.sha256(row_hashes).hexdigest()


def parse_percentage(value: object) -> float:
    if isinstance(value, str):
        return float(value.strip().rstrip("%"))
    return float(value) if pd.notna(value) else np.nan


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add documented application-time ratios and duration features."""
    frame = frame.copy()

    frame["term_months"] = pd.to_numeric(frame["term"].str.extract(r"(\d+)")[0], errors="coerce")
    frame["emp_length_years"] = pd.to_numeric(
        frame["emp_length"].str.extract(r"(\d+)")[0], errors="coerce"
    )
    frame["int_rate"] = frame["int_rate"].map(parse_percentage)
    frame["revol_util"] = frame["revol_util"].map(parse_percentage)
    frame["fico_mid"] = (frame["fico_range_low"] + frame["fico_range_high"]) / 2
    frame["loan_to_income"] = frame["loan_amnt"] / frame["annual_inc"].replace(0, np.nan)
    frame["monthly_obligation_ratio"] = (
        frame["installment"] / (frame["annual_inc"].replace(0, np.nan) / 12)
    )

    issue_date = pd.to_datetime(frame["issue_d"], format="%b-%Y", errors="coerce")
    credit_start = pd.to_datetime(frame["earliest_cr_line"], format="%b-%Y", errors="coerce")
    frame["credit_history_months"] = (
        (issue_date.dt.year - credit_start.dt.year) * 12
        + issue_date.dt.month
        - credit_start.dt.month
    )
    frame["issue_year"] = issue_date.dt.year
    frame["issue_month"] = issue_date.dt.month
    frame["_issue_date"] = issue_date
    return frame


def load_terminal_loans(
    path: Path = DEFAULT_ACCEPTED_PATH,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Load terminal accepted loans and avoid post-origination fields."""
    frames = []
    row_limit = max_rows
    for chunk in pd.read_csv(
        path,
        usecols=["loan_status", *APPLICATION_FEATURES],
        chunksize=100_000,
        low_memory=False,
    ):
        target = derive_target(chunk["loan_status"])
        chunk = chunk[target.notna()].copy()
        chunk["target"] = target[target.notna()].astype("int8")
        chunk = engineer_features(chunk)
        frames.append(chunk)
        if row_limit is not None and sum(len(frame) for frame in frames) >= row_limit:
            break

    frame = pd.concat(frames, ignore_index=True)
    if max_rows is not None:
        frame = frame.head(max_rows).copy()
    frame = frame.drop(columns=["loan_status", "issue_d", "earliest_cr_line", "term", "emp_length"])
    return frame


def chronological_split(
    frame: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> SplitData:
    """Split by application issue date to prevent future information leakage."""
    frame = frame.sort_values("_issue_date").reset_index(drop=True)
    frame = frame[frame["_issue_date"].notna()].copy()

    train_end = int(len(frame) * train_fraction)
    validation_end = int(len(frame) * (train_fraction + validation_fraction))
    train = frame.iloc[:train_end].copy()
    validation = frame.iloc[train_end:validation_end].copy()
    test = frame.iloc[validation_end:].copy()
    return SplitData(train=train, validation=validation, test=test)


def make_preprocessor(frame: pd.DataFrame) -> ColumnTransformer:
    """Build training-fitted preprocessing for numeric and categorical fields."""
    excluded = {"target", "_issue_date"}
    feature_names = [column for column in frame.columns if column not in excluded]
    numeric = [column for column in feature_names if pd.api.types.is_numeric_dtype(frame[column])]
    categorical = [column for column in feature_names if column not in numeric]

    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ]
    )


def split_features(
    split: SplitData,
) -> tuple[
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.Series,
]:
    columns = [column for column in split.train.columns if column not in {"target", "_issue_date"}]
    return (
        split.train[columns],
        split.train["target"],
        split.validation[columns],
        split.validation["target"],
        split.test[columns],
        split.test["target"],
    )
