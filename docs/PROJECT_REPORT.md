# NOVA Credit Risk Project Report

## Objective

NOVA is a decision-support credit-risk prototype that predicts terminal loan default probability from application-time accepted-loan information.

## Dataset

The accepted dataset contains 2,260,701 rows and 151 columns. The rejected dataset contains 27,648,741 rows and 9 application fields but no repayment outcome or common loan identifier.

The terminal-outcome sample uses `loan_status` as the only target source and excludes unresolved statuses. Duplicate, missing-value, feature-role and leakage findings are documented in `docs/DATA_INSPECTION.md`.

## Architecture

- Data: Pandas chunked loading and application-time feature engineering
- SQL: SQLAlchemy with SQLite/local PostgreSQL-compatible configuration
- Models: scikit-learn and XGBoost pipelines
- Neural network: PyTorch multilayer classifier
- Explainability: SHAP tree explanations
- Serving: FastAPI and Pydantic
- Interface: Streamlit and Plotly
- Tracking: MLflow-compatible local tracking hooks
- Deployment: Docker and Docker Compose

## Verification snapshot

The 300,000-row demonstration run used 210,000 chronological training rows, 45,000 validation rows and 45,000 holdout rows. The XGBoost model was selected using validation PR-AUC.

Its holdout results and all model-comparison results are stored in `models/model_results.json`; EDA, SHAP and learning curves are stored in `data/eda/` and `models/`.

## Risk calculations

The risk engine calculates:

`ECL = PD x LGD x EAD x scenario weight`

The API/dashboard example uses a 45% assumed LGD and a scenario weight of 1.0. These are not observed portfolio parameters. No claim of IFRS 9 or regulatory compliance is made.
