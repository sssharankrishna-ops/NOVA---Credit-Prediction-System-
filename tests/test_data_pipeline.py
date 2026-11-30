from pathlib import Path

import pandas as pd

from src.data_pipeline import (
    BAD_STATUSES,
    GOOD_STATUSES,
    chronological_split,
    derive_target,
    engineer_features,
)


def test_target_mapping() -> None:
    statuses = pd.Series([*GOOD_STATUSES, *BAD_STATUSES, "Current"])
    target = derive_target(statuses)
    assert target.notna().sum() == len(GOOD_STATUSES) + len(BAD_STATUSES)
    assert set(target.dropna().unique()).issubset({0, 1})


def test_engineered_features_are_application_time() -> None:
    frame = pd.DataFrame(
        {
            "term": ["36 months"],
            "emp_length": ["10+ years"],
            "int_rate": ["12.5%"],
            "revol_util": ["45%"],
            "fico_range_low": [700],
            "fico_range_high": [704],
            "loan_amnt": [12000],
            "annual_inc": [60000],
            "installment": [400],
            "issue_d": ["Jan-2020"],
            "earliest_cr_line": ["Jan-2010"],
        }
    )
    engineered = engineer_features(frame)
    assert engineered.loc[0, "term_months"] == 36
    assert engineered.loc[0, "emp_length_years"] == 10
    assert engineered.loc[0, "fico_mid"] == 702
    assert engineered.loc[0, "credit_history_months"] == 120
    assert 0 < engineered.loc[0, "loan_to_income"] < 1


def test_chronological_split_is_ordered() -> None:
    frame = pd.DataFrame(
        {
            "target": [0, 1] * 50,
            "_issue_date": pd.date_range("2010-01-01", periods=100, freq="D"),
        }
    )
    split = chronological_split(frame)
    assert split.train["_issue_date"].max() <= split.validation["_issue_date"].min()
    assert split.validation["_issue_date"].max() <= split.test["_issue_date"].min()
