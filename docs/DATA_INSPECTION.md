# Phase 1 Dataset Inspection

## Accepted-loan dataset

- File: `accepted_2007_to_2018q4.csv/accepted_2007_to_2018Q4.csv`
- Rows: 2,260,701
- Columns: 151
- Exact duplicate rows detected within chunks: 0
- Numeric columns: 115
- Categorical/text columns: 36

### Loan-status distribution

| Status | Count |
|---|---:|
| <NA> | 33 |
| Charged Off | 268,559 |
| Current | 878,317 |
| Default | 40 |
| Does not meet the credit policy. Status:Charged Off | 761 |
| Does not meet the credit policy. Status:Fully Paid | 1,988 |
| Fully Paid | 1,076,751 |
| In Grace Period | 8,436 |
| Late (16-30 days) | 4,349 |
| Late (31-120 days) | 21,467 |

### Initial target definition

The model target is derived from `loan_status` using terminal outcomes:

- Bad/default = `Charged Off`, `Default`, and `Does not meet the credit policy. Status:Charged Off`
- Good/paid = `Fully Paid` and `Does not meet the credit policy. Status:Fully Paid`
- Excluded from the binary training sample = `Current`, grace-period and late-payment statuses, plus missing status

This yields 1,348,099 terminal observations with 269,360 bad outcomes (19.98% positive-class share).

The statuses are therefore used as observed outcomes, not as predictors. `loan_status` must be excluded from model features.

### Rejected-loan dataset

- File: `rejected_2007_to_2018q4.csv/rejected_2007_to_2018Q4.csv`
- Rows: 27,648,741
- Columns: 9
- Columns: Amount Requested, Application Date, Loan Title, Risk_Score, Debt-To-Income Ratio, Zip Code, State, Employment Length, Policy Code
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
- Chunk-level duplicate counts in the rejected dataset: 152,047; these represent exact duplicates within chunks and require identity-based validation before deduplication.

The detailed field-level data dictionary is in `data/accepted_data_dictionary.csv`.
