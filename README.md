# NOVA - AI Credit Risk Prediction System

Decision-support prototype for credit-risk analysis using observed accepted-loan outcomes.
This system predicts relative default risk; it does not approve or reject applications autonomously.

## Phase 1 Status

The full dataset inspection and field-level data dictionary are available in:

- `docs/DATA_INSPECTION.md`
- `data/accepted_data_dictionary.csv`
- `data/inspection_report.json`

## Quick Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and configure local paths or database credentials.

## Run the API

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

API documentation: `http://127.0.0.1:8000/docs`

## Run the dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/dashboard.py --server.address=127.0.0.1 --server.port=8501
```

Customers create an account from the portal or sign in with their email and password.
Passwords are stored as PBKDF2-SHA256 hashes; API sessions are HMAC-signed and expire
after 12 hours. Assessment history is scoped by customer account.

Set `NOVA_API_URL` to the FastAPI base URL. The dashboard sends assessment
payloads to `POST /predict`; it does not calculate the model probability locally.
Configure `NOVA_ADMIN_EMAIL`, `NOVA_ADMIN_PASSWORD`, and `NOVA_AUTH_SECRET` in `.env`
for the separate administrator login. Administrators can review portfolio totals,
model metrics, and paginated assessment summaries; customers can see only their own
assessments. The system stores assessment summaries (amount, purpose, score, risk band
and estimated loss), not the full application form in history.

Configure `NOVA_AUTH_SECRET` to a long, unique random value before deployment. If
unset, the API generates an in-memory secret and existing sessions will expire when
the API process restarts. Use HTTPS, rate limiting, account recovery, and a managed
identity service before production use; this prototype does not implement email
verification or password-reset flows.

## Explainability and local language model

Every individual prediction includes local SHAP factors from the selected model.
The default explanation is assembled deterministically from the model probability,
risk band, requested amount, and those verified SHAP contributions.

To enable the optional LangChain/Hugging Face factor selector, set
`NOVA_EXPLANATION_MODE=huggingface` and `NOVA_EXPLANATION_MODEL` to a local
Transformers sequence-to-sequence model directory. The model runs locally and is
only asked to select indices from the verified SHAP factors. Its generated prose,
numbers, risk labels, and borrower claims are never returned to the user; a
deterministic summary constructs the final wording. If the selection is malformed,
missing, unavailable, or the model directory is invalid, the API logs the issue
and uses the structured fallback. No model is downloaded automatically.

## Train and evaluate

```powershell
python scripts/inspect_datasets.py
python scripts/build_phase1_documentation.py
python scripts/run_eda.py
python -m src.model_training
python -m src.pytorch_model
python -m src.explainability
python -m pytest -q
```

## Docker

```powershell
docker compose up --build
```

## Target and modeling scope

The binary target is derived only from terminal accepted-loan statuses:

- Good: `Fully Paid` and policy-fully-paid
- Bad: `Charged Off`, `Default`, and policy-charge-off
- Excluded: current, late, grace-period and missing statuses

The initial 300,000-row demonstration split is chronological and leakage-safe. It excludes post-origination repayment, recovery, settlement and hardship fields. The rejected-loan dataset has no outcome field or reliable join key and is not included in supervised training.

## Financial-risk assumptions

PD comes from the selected model. Risk bands are Low below 20%, Medium from 20% below 50%, and High at 50% or above.

The dashboard/API ECL example uses an explicit illustrative LGD of 45%. It does not represent a validated portfolio LGD or IFRS 9 staging framework.

## Limitations

- The prototype uses a 300,000-row demonstration sample, not the full accepted-loan population.
- Geography and model outcomes require fairness review before use.
- The model predicts terminal historical outcomes and must not be interpreted as regulatory compliance.
- 12-month and lifetime ECL, discounting and scenario weighting require verified horizon and staging inputs.
- Hugging Face/LangChain is represented by a constrained structured summary generator; it never receives free-text borrower data or changes model predictions.
