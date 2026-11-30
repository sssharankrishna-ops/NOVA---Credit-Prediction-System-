"""FastAPI service for credit-risk predictions and model metadata."""

from __future__ import annotations

import json
import base64
import hashlib
import hmac
import os
import re
import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.exc import IntegrityError
from sqlalchemy import desc, func

from src.database import (
    CustomerAccount,
    PredictionHistory,
    get_session,
    init_database,
)
from src.explainability import explain_application
from src.llm_explanations import create_grounded_explanation
from src.risk_engine import calculate_ecl, classify_risk


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "selected_credit_model.joblib"
TOKEN_SECRET = os.getenv("NOVA_AUTH_SECRET", "").encode("utf-8") or secrets.token_bytes(32)
ADMIN_EMAIL = os.getenv("NOVA_ADMIN_EMAIL", "").strip().lower()
ADMIN_PASSWORD = os.getenv("NOVA_ADMIN_PASSWORD", "")
TOKEN_TTL_SECONDS = 12 * 60 * 60
PASSWORD_ITERATIONS = 310_000
BEARER = HTTPBearer(auto_error=False)


class CreditApplication(BaseModel):
    loan_amnt: float = Field(gt=0)
    term: str = "36 months"
    int_rate: float = Field(ge=0)
    installment: float = Field(ge=0)
    grade: str = "B"
    sub_grade: str = "B1"
    emp_length: str = "10+ years"
    home_ownership: str = "RENT"
    annual_inc: float = Field(gt=0)
    verification_status: str = "Not Verified"
    issue_d: str = "Jan-2020"
    purpose: str = "debt_consolidation"
    addr_state: str = "CA"
    dti: float = Field(ge=0)
    delinq_2yrs: float = Field(ge=0)
    earliest_cr_line: str = "Jan-2010"
    fico_range_low: float = Field(ge=300, le=850)
    fico_range_high: float = Field(ge=300, le=850)
    inq_last_6mths: float = Field(ge=0)
    open_acc: float = Field(ge=0)
    pub_rec: float = Field(ge=0)
    revol_bal: float = Field(ge=0)
    revol_util: float = Field(ge=0)
    total_acc: float = Field(ge=0)


class BatchRequest(BaseModel):
    applications: list[CreditApplication]


class CustomerRegistration(BaseModel):
    display_name: str = Field(min_length=2, max_length=100)
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=10, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", normalized):
            raise ValueError("Enter a valid email address.")
        return normalized

    @field_validator("display_name")
    @classmethod
    def trim_text(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Full name cannot be blank.")
        return normalized

    @field_validator("password")
    @classmethod
    def reject_blank_password(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Password cannot be blank.")
        return value


class CustomerLogin(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        return value.strip().lower()


@dataclass(frozen=True)
class AuthenticatedUser:
    role: str
    email: str
    display_name: str
    customer_id: int | None = None


@asynccontextmanager
async def lifespan(application: FastAPI):
    init_database()
    yield


app = FastAPI(
    title="NOVA Credit Risk API",
    version="0.1.0",
    lifespan=lifespan,
)


def _hash_password(password: str, salt: bytes | None = None) -> str:
    actual_salt = salt or secrets.token_bytes(16)
    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        actual_salt,
        PASSWORD_ITERATIONS,
    )
    return "pbkdf2_sha256${}${}${}".format(
        PASSWORD_ITERATIONS,
        base64.urlsafe_b64encode(actual_salt).decode("ascii"),
        base64.urlsafe_b64encode(derived).decode("ascii"),
    )


DUMMY_PASSWORD_HASH = _hash_password(secrets.token_urlsafe(32))


def _verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, iterations, salt_text, expected = encoded.split("$")
        if algorithm != "pbkdf2_sha256":
            return False
        salt = base64.urlsafe_b64decode(salt_text.encode("ascii"))
        actual = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            int(iterations),
        )
        return hmac.compare_digest(
            base64.urlsafe_b64encode(actual).decode("ascii"),
            expected,
        )
    except (ValueError, TypeError):
        return False


def _encode_token(
    *,
    role: str,
    email: str,
    display_name: str,
    customer_id: int | None = None,
) -> str:
    payload = {
        "sub": customer_id,
        "email": email,
        "name": display_name,
        "role": role,
        "exp": int(time.time()) + TOKEN_TTL_SECONDS,
    }
    encoded_payload = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    ).rstrip(b"=")
    signature = hmac.new(TOKEN_SECRET, encoded_payload, hashlib.sha256).digest()
    encoded_signature = base64.urlsafe_b64encode(signature).rstrip(b"=")
    return f"{encoded_payload.decode('ascii')}.{encoded_signature.decode('ascii')}"


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(BEARER),
) -> AuthenticatedUser:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Customer sign-in required.")
    try:
        encoded_payload, encoded_signature = credentials.credentials.split(".", 1)
        expected_signature = hmac.new(
            TOKEN_SECRET,
            encoded_payload.encode("ascii"),
            hashlib.sha256,
        ).digest()
        supplied_signature = base64.urlsafe_b64decode(
            encoded_signature + "=" * (-len(encoded_signature) % 4)
        )
        if not hmac.compare_digest(expected_signature, supplied_signature):
            raise ValueError("Invalid token signature")
        payload_bytes = base64.urlsafe_b64decode(
            encoded_payload + "=" * (-len(encoded_payload) % 4)
        )
        payload = json.loads(payload_bytes)
        if int(payload["exp"]) < int(time.time()):
            raise ValueError("Token expired")
        role = str(payload["role"])
        email = str(payload["email"])
        display_name = str(payload["name"])
        customer_id = int(payload["sub"]) if payload["sub"] is not None else None
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        raise HTTPException(status_code=401, detail="Invalid or expired customer session.")

    if role == "admin":
        if not ADMIN_EMAIL or not ADMIN_PASSWORD or email != ADMIN_EMAIL:
            raise HTTPException(status_code=401, detail="Administrator session is no longer valid.")
        return AuthenticatedUser(role=role, email=email, display_name=display_name)
    if role != "customer" or customer_id is None:
        raise HTTPException(status_code=401, detail="Invalid customer session.")

    with get_session() as session:
        customer = session.get(CustomerAccount, customer_id)
        if customer is None:
            raise HTTPException(status_code=401, detail="Customer account no longer exists.")
        return AuthenticatedUser(
            role="customer",
            email=customer.email,
            display_name=customer.display_name,
            customer_id=customer.customer_id,
        )


def require_admin(
    user: AuthenticatedUser = Depends(get_current_user),
) -> AuthenticatedUser:
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Administrator access required.")
    return user


def application_frame(application: CreditApplication) -> pd.DataFrame:
    from src.data_pipeline import engineer_features

    return engineer_features(pd.DataFrame([application.model_dump()])).drop(
        columns=["issue_d", "earliest_cr_line", "term", "emp_length", "loan_status"]
        if "loan_status" in application.model_dump()
        else ["issue_d", "earliest_cr_line", "term", "emp_length"]
    )


@app.post("/auth/register", status_code=201)
def register_customer(registration: CustomerRegistration) -> dict:
    if ADMIN_EMAIL and registration.email == ADMIN_EMAIL:
        raise HTTPException(status_code=409, detail="This email is reserved for an administrator.")
    with get_session() as session:
        existing = (
            session.query(CustomerAccount)
            .filter(CustomerAccount.email == registration.email)
            .first()
        )
        if existing is not None:
            raise HTTPException(status_code=409, detail="An account with this email already exists.")
        customer = CustomerAccount(
            email=registration.email,
            display_name=registration.display_name,
            password_hash=_hash_password(registration.password),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        session.add(customer)
        try:
            session.commit()
        except IntegrityError as error:
            session.rollback()
            raise HTTPException(
                status_code=409,
                detail="An account with this email already exists.",
            ) from error
        session.refresh(customer)
        return {
            "access_token": _encode_token(
                role="customer",
                email=customer.email,
                display_name=customer.display_name,
                customer_id=customer.customer_id,
            ),
            "token_type": "bearer",
            "customer": {
                "id": customer.customer_id,
                "email": customer.email,
                "display_name": customer.display_name,
                "role": "customer",
            },
        }


@app.post("/auth/login")
def login_customer(credentials: CustomerLogin) -> dict:
    if ADMIN_EMAIL and ADMIN_PASSWORD and credentials.email == ADMIN_EMAIL:
        if not hmac.compare_digest(
            credentials.password.encode("utf-8"),
            ADMIN_PASSWORD.encode("utf-8"),
        ):
            raise HTTPException(status_code=401, detail="Email or password is incorrect.")
        return {
            "access_token": _encode_token(
                role="admin",
                email=ADMIN_EMAIL,
                display_name="Administrator",
            ),
            "token_type": "bearer",
            "customer": {
                "id": None,
                "email": ADMIN_EMAIL,
                "display_name": "Administrator",
                "role": "admin",
            },
        }
    with get_session() as session:
        customer = (
            session.query(CustomerAccount)
            .filter(CustomerAccount.email == credentials.email)
            .first()
        )
        password_matches = (
            _verify_password(credentials.password, customer.password_hash)
            if customer is not None
            else _verify_password(credentials.password, DUMMY_PASSWORD_HASH)
        )
        if customer is None or not password_matches:
            raise HTTPException(status_code=401, detail="Email or password is incorrect.")
        return {
            "access_token": _encode_token(
                role="customer",
                email=customer.email,
                display_name=customer.display_name,
                customer_id=customer.customer_id,
            ),
            "token_type": "bearer",
            "customer": {
                "id": customer.customer_id,
                "email": customer.email,
                "display_name": customer.display_name,
                "role": "customer",
            },
        }


@app.get("/auth/me")
def customer_profile(
    customer: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    return {
        "id": customer.customer_id,
        "email": customer.email,
        "display_name": customer.display_name,
        "role": customer.role,
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_artifact_exists": MODEL_PATH.exists()}


@app.get("/model-info")
def model_info() -> dict:
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model artifact not found")
    result_path = ROOT / "models" / "model_results.json"
    results = json.loads(result_path.read_text()) if result_path.exists() else {}
    return {
        "model_type": results.get("selected_model", "unknown"),
        "model_version": "1.0.0",
        "training_rows": results.get("training_rows"),
        "test_metrics": results.get("test_metrics"),
        "prediction_type": "terminal loan default probability",
    }


@app.post("/predict")
def predict(
    application: CreditApplication,
    customer: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model artifact not found")
    model = joblib.load(MODEL_PATH)
    features = application_frame(application)
    probability = float(model.predict_proba(features)[:, 1][0])
    category = classify_risk(probability)
    ecl = calculate_ecl(probability, 0.45, application.loan_amnt)
    factors = explain_application(model, features)
    explanation = create_grounded_explanation(
        probability=probability,
        risk_category=category,
        loan_amount=application.loan_amnt,
        top_factors=factors,
        mode=os.getenv("NOVA_EXPLANATION_MODE", "template"),
    )
    with get_session() as session:
        session.add(
            PredictionHistory(
                customer_id=customer.customer_id,
                loan_amount=application.loan_amnt,
                loan_purpose=application.purpose,
                predicted_probability=probability,
                risk_category=category,
                model_version="1.0.0",
                predicted_at=datetime.now(timezone.utc).isoformat(),
                ecl=ecl,
            )
        )
        session.commit()
    return {
        "probability_of_default": probability,
        "risk_category": category,
        "ecl": ecl,
        "model_version": "1.0.0",
        "explanation": explanation["text"],
        "explanation_mode": explanation["mode"],
        "top_factors": factors,
        "disclaimer": "Decision support only; not an approval or rejection decision.",
    }


@app.post("/predict/batch")
def predict_batch(
    request: BatchRequest,
    customer: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model artifact not found")
    if len(request.applications) > 1000:
        raise HTTPException(status_code=422, detail="Maximum batch size is 1000")
    model = joblib.load(MODEL_PATH)
    frames = [application_frame(application) for application in request.applications]
    probability = model.predict_proba(pd.concat(frames, ignore_index=True))[:, 1]
    predictions = []
    for application, value in zip(request.applications, probability):
        value = float(value)
        with get_session() as session:
            session.add(
                PredictionHistory(
                    customer_id=customer.customer_id,
                    loan_amount=application.loan_amnt,
                    loan_purpose=application.purpose,
                    predicted_probability=value,
                    risk_category=classify_risk(value),
                    model_version="1.0.0",
                    predicted_at=datetime.now(timezone.utc).isoformat(),
                    ecl=calculate_ecl(value, 0.45, application.loan_amnt),
                )
            )
            session.commit()
        predictions.append(
            {
                "probability_of_default": value,
                "risk_category": classify_risk(value),
                "ecl": calculate_ecl(value, 0.45, application.loan_amnt),
            }
        )
    return {"predictions": predictions}


@app.get("/risk-history")
def risk_history(
    limit: int = 100,
    customer: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    limit = min(max(limit, 1), 1000)
    with get_session() as session:
        query = session.query(PredictionHistory)
        if customer.role != "admin":
            query = query.filter(PredictionHistory.customer_id == customer.customer_id)
        rows = query.order_by(PredictionHistory.prediction_id.desc()).limit(limit).all()
        return {
            "records": [
                {
                    "prediction_id": row.prediction_id,
                    "loan_amount": row.loan_amount,
                    "loan_purpose": row.loan_purpose,
                    "predicted_probability": row.predicted_probability,
                    "risk_category": row.risk_category,
                    "model_version": row.model_version,
                    "predicted_at": row.predicted_at,
                    "ecl": row.ecl,
                }
                for row in rows
            ]
        }


@app.get("/admin/overview")
def admin_overview(
    _: AuthenticatedUser = Depends(require_admin),
) -> dict:
    with get_session() as session:
        total_customers = session.query(func.count(CustomerAccount.customer_id)).scalar() or 0
        total_assessments, average_pd = session.query(
            func.count(PredictionHistory.prediction_id),
            func.avg(PredictionHistory.predicted_probability),
        ).one()
        risk_counts = dict(
            session.query(
                PredictionHistory.risk_category,
                func.count(PredictionHistory.prediction_id),
            )
            .group_by(PredictionHistory.risk_category)
            .all()
        )
    result_path = ROOT / "models" / "model_results.json"
    model_results = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {}
    return {
        "total_customers": total_customers,
        "total_assessments": total_assessments or 0,
        "average_probability_of_default": average_pd,
        "risk_distribution": risk_counts,
        "model": model_results,
    }


@app.get("/admin/assessments")
def admin_assessments(
    limit: int = 100,
    offset: int = 0,
    _: AuthenticatedUser = Depends(require_admin),
) -> dict:
    limit = min(max(limit, 1), 500)
    offset = max(offset, 0)
    with get_session() as session:
        total = session.query(func.count(PredictionHistory.prediction_id)).scalar() or 0
        rows = (
            session.query(PredictionHistory, CustomerAccount.email, CustomerAccount.display_name)
            .outerjoin(
                CustomerAccount,
                PredictionHistory.customer_id == CustomerAccount.customer_id,
            )
            .order_by(desc(PredictionHistory.prediction_id))
            .offset(offset)
            .limit(limit)
            .all()
        )
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "records": [
            {
                "prediction_id": row.prediction_id,
                "customer_email": email or "Administrator / legacy record",
                "customer_name": display_name or "Administrator / legacy record",
                "loan_amount": row.loan_amount,
                "loan_purpose": row.loan_purpose,
                "predicted_probability": row.predicted_probability,
                "risk_category": row.risk_category,
                "model_version": row.model_version,
                "predicted_at": row.predicted_at,
                "ecl": row.ecl,
            }
            for row, email, display_name in rows
        ],
    }


@app.get("/model-performance")
def model_performance() -> dict:
    result_path = ROOT / "models" / "model_results.json"
    if not result_path.exists():
        raise HTTPException(status_code=503, detail="Performance results not found")
    return json.loads(result_path.read_text(encoding="utf-8"))
