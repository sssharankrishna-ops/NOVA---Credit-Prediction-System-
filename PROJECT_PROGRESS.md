# Project Progress

## Phase 1: Dataset Inspection
- Status: Complete
- Accepted-loan dataset: 2,260,701 rows, 151 columns
- Rejected-loan dataset: 27,648,741 rows, 9 columns
- Initial target: terminal `loan_status` outcomes
- Rejected dataset: no join key or repayment outcome; excluded from supervised training

## Phase 2: Project Setup
- Status: Complete
- Python project structure and dependency manifest created

## Phase 3: Data Pipeline
- Status: Complete
- 300,000-row terminal-outcome demonstration split loaded successfully
- Chronological train/validation/test split implemented

## Phase 4: SQL Database
- Status: Complete
- SQLAlchemy SQLite persistence initialized for loans and prediction history

## Phase 5: Modeling
- Status: Complete
- Five traditional model baselines trained
- XGBoost selected by validation PR-AUC
- PyTorch baseline trained and compared

## Phase 6: Risk and Explainability
- Status: Complete
- PD/risk/ECL functions implemented
- SHAP summary generated
- Grounded structured explanation generator implemented

## Phase 7: API and Dashboard
- Status: Complete
- FastAPI health, metadata, prediction, history and performance endpoints implemented
- Streamlit dashboard implemented

## Phase 8: Deployment
- Status: Complete
- Dockerfile, Docker Compose and environment template created
- MLflow configured with SQLite tracking backend

## Phase 9: Testing and Documentation
- Status: Complete
- 23 focused tests pass
- README and project report updated
- Dataset dictionary and EDA/report artifacts generated

## Phase 10: Grounded Generative Explanations
- Status: Complete
- Individual prediction responses include local SHAP factors
- Optional local LangChain/Hugging Face selector is restricted to approved factor indices
- Deterministic explanation text preserves model outputs and avoids generated borrower facts
- Invalid, unavailable, or malformed local models safely fall back to the grounded structured summary
- Phase 10 coverage includes valid/invalid factor selection and structured fallback behavior

## Frontend/Backend Integration
- Status: Complete
- Login gate added with configurable prototype credentials
- Executive Overview and Credit Assessment views added
- Streamlit uses `NOVA_API_URL` and calls `POST /predict`
- Verified browser round trip: `POST /predict` returned 200
- Verified example: 34.7% Probability of Default, Medium risk, $2,341.73 illustrative ECL
