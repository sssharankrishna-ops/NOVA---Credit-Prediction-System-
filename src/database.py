"""SQLAlchemy persistence for credit-risk assessments."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import Float, Integer, String, create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


load_dotenv()
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE_URL = f"sqlite:///{(ROOT / 'data' / 'credit_risk.db').as_posix()}"
DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)


class Base(DeclarativeBase):
    pass


class LoanRecord(Base):
    __tablename__ = "loans"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    issued_at: Mapped[str | None] = mapped_column(String, nullable=True)
    loan_amount: Mapped[float | None] = mapped_column(Float, nullable=True)
    annual_income: Mapped[float | None] = mapped_column(Float, nullable=True)
    purpose: Mapped[str | None] = mapped_column(String, nullable=True)


class CustomerAccount(Base):
    __tablename__ = "customer_accounts"

    customer_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(254), unique=True, nullable=False, index=True)
    display_name: Mapped[str] = mapped_column(String(100), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(256), nullable=False)
    created_at: Mapped[str] = mapped_column(String, nullable=False)


class PredictionHistory(Base):
    __tablename__ = "prediction_history"

    prediction_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    loan_id: Mapped[str | None] = mapped_column(String, nullable=True)
    loan_amount: Mapped[float | None] = mapped_column(Float, nullable=True)
    loan_purpose: Mapped[str | None] = mapped_column(String, nullable=True)
    predicted_probability: Mapped[float] = mapped_column(Float, nullable=False)
    risk_category: Mapped[str] = mapped_column(String, nullable=False)
    model_version: Mapped[str] = mapped_column(String, nullable=False)
    predicted_at: Mapped[str] = mapped_column(String, nullable=False)
    ecl: Mapped[float | None] = mapped_column(Float, nullable=True)


class ModelPerformance(Base):
    __tablename__ = "model_performance"

    performance_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String, nullable=False)
    model_version: Mapped[str] = mapped_column(String, nullable=False)
    roc_auc: Mapped[float | None] = mapped_column(Float, nullable=True)
    pr_auc: Mapped[float | None] = mapped_column(Float, nullable=True)
    accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)
    evaluated_at: Mapped[str] = mapped_column(String, nullable=False)


engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {})
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def init_database() -> None:
    (ROOT / "data").mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(engine)
    columns = {
        column["name"]
        for column in inspect(engine).get_columns(PredictionHistory.__tablename__)
    }
    with engine.begin() as connection:
        if "customer_id" not in columns:
            connection.execute(
                text("ALTER TABLE prediction_history ADD COLUMN customer_id INTEGER")
            )
        if "loan_amount" not in columns:
            connection.execute(
                text("ALTER TABLE prediction_history ADD COLUMN loan_amount FLOAT")
            )
        if "loan_purpose" not in columns:
            connection.execute(
                text("ALTER TABLE prediction_history ADD COLUMN loan_purpose VARCHAR")
            )
        if "customer_id" not in columns:
            connection.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_prediction_history_customer_id "
                    "ON prediction_history (customer_id)"
                )
            )


def get_session() -> Session:
    return SessionLocal()
