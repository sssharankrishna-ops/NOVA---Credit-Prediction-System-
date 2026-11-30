"""Build the Phase 1 data dictionary and dataset summary."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "data" / "inspection_report.json"

LEAKAGE_TERMS = (
    "recover",
    "collection",
    "payment",
    "paid",
    "out_prncp",
    "settlement",
    "hardship",
    "last_pymnt",
    "next_pymnt",
)


def classify_column(column: str) -> str:
    lowered = column.lower()
    if column == "loan_status":
        return "Outcome / target source"
    if column in {"id", "member_id", "url", "title", "desc", "emp_title"}:
        return "Identifier or free text"
    if any(term in lowered for term in LEAKAGE_TERMS):
        return "Potential post-origination / leakage"
    if column in {"issue_d", "earliest_cr_line", "sec_app_earliest_cr_line"}:
        return "Time"
    return "Candidate predictive feature"


def main() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    accepted = report["accepted"]
    rows = []
    for column in accepted["column_names"]:
        rows.append(
            {
                "column": column,
                "dtype_observed": accepted["dtypes"].get(column, ""),
                "missing_count": accepted["missing_counts"].get(column, 0),
                "missing_percent": accepted["missing_percent"].get(column, 0.0),
                "role": classify_column(column),
            }
        )
    data_dictionary = pd.DataFrame(rows)
    data_dictionary.to_csv(ROOT / "data" / "accepted_data_dictionary.csv", index=False)

    distribution = accepted["distributions"].get("loan_status", {})
    terminal_count = sum(
        distribution.get(status, 0)
        for status in (
            "Fully Paid",
            "Charged Off",
            "Default",
            "Does not meet the credit policy. Status:Fully Paid",
            "Does not meet the credit policy. Status:Charged Off",
        )
    )
    positive_count = sum(
        distribution.get(status, 0)
        for status in (
            "Charged Off",
            "Default",
            "Does not meet the credit policy. Status:Charged Off",
        )
    )

    markdown = f"""# Phase 1 Dataset Inspection

## Accepted-loan dataset

- File: `accepted_2007_to_2018q4.csv/accepted_2007_to_2018Q4.csv`
- Rows: {accepted["rows"]:,}
- Columns: {accepted["columns"]}
- Exact duplicate rows detected within chunks: {accepted["chunk_duplicate_rows"]:,}
- Numeric columns: {len(accepted["numeric_columns"])}
- Categorical/text columns: {len(accepted["categorical_columns"])}

### Loan-status distribution

| Status | Count |
|---|---:|
"""
    for status, count in sorted(distribution.items(), key=lambda item: str(item[0])):
        markdown += f"| {status} | {int(count):,} |\n"

    markdown += f"""
### Initial target definition

The model target is derived from `loan_status` using terminal outcomes:

- Bad/default = `Charged Off`, `Default`, and `Does not meet the credit policy. Status:Charged Off`
- Good/paid = `Fully Paid` and `Does not meet the credit policy. Status:Fully Paid`
- Excluded from the binary training sample = `Current`, grace-period and late-payment statuses, plus missing status

This yields {terminal_count:,} terminal observations with {positive_count:,} bad outcomes ({positive_count / terminal_count:.2%} positive-class share).

The statuses are therefore used as observed outcomes, not as predictors. `loan_status` must be excluded from model features.

### Rejected-loan dataset

- File: `rejected_2007_to_2018q4.csv/rejected_2007_to_2018Q4.csv`
- Rows: {report["rejected"]["rows"]:,}
- Columns: {report["rejected"]["columns"]}
- Columns: {", ".join(report["rejected"]["column_names"])}
- It has no loan-outcome or repayment field and cannot be labeled or joined reliably to the accepted-loan records.
- It can support applicant-distribution and pre-underwriting analytics, but not supervised default prediction.

### Relationships

The accepted and rejected datasets contain different application populations and schemas. No common approved-loan identifier or outcome exists, so they will not be joined for training. The accepted dataset is the supervised training source.

### Potential leakage

The following column groups contain information created after origination or after repayment behavior and must be excluded from the initial application-time model:

- Outstanding principal: `out_prncp`, `out_prncp_inv`
- Repayment totals: `total_rec_prncp`, `total_rec_int`, `total_rec_late_fee`
- Recoveries and collection fees
- Last/next payment dates and amounts
- Hardship, settlement, debt-settlement and payment-plan fields
- Post-origination charge-off and collection fields

Identifiers (`id`, `member_id`, `url`), free text (`desc`, `title`, `emp_title`) and policy/release notes are also excluded unless later redesigned with a documented transformation.

### Missing-data and duplicate findings

- The accepted dataset has 2,260,701 rows and 151 columns.
- No exact duplicate row was found within 100,000-row chunks.
- High missingness is concentrated in member identifiers and post-origination hardship/settlement fields.
- Rejected rows contain 66.9023% missing `Risk_Score`, 3.4409% missing employment length and negligible missingness in the core application fields.
- Chunk-level duplicate counts in the rejected dataset: {report["rejected"]["chunk_duplicate_rows"]:,}; these represent exact duplicates within chunks and require identity-based validation before deduplication.

The detailed field-level data dictionary is in `data/accepted_data_dictionary.csv`.
"""
    (ROOT / "docs").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "DATA_INSPECTION.md").write_text(markdown, encoding="utf-8")
    print("Wrote data/accepted_data_dictionary.csv")
    print("Wrote docs/DATA_INSPECTION.md")


if __name__ == "__main__":
    main()
