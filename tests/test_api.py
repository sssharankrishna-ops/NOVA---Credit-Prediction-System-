from uuid import uuid4

from fastapi.testclient import TestClient

from src.api import app
from src.database import CustomerAccount, PredictionHistory, get_session
from src import api as api_module


def test_health_endpoint() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_customer_auth_and_history_are_isolated() -> None:
    with TestClient(app) as client:
        suffix = uuid4().hex
        first = client.post(
            "/auth/register",
            json={
                "display_name": "Avery Customer",
                "email": f"avery-{suffix}@example.test",
                "password": "StrongPassphrase1",
            },
        )
        second = client.post(
            "/auth/register",
            json={
                "display_name": "Jordan Customer",
                "email": f"jordan-{suffix}@example.test",
                "password": "DifferentPassphrase2",
            },
        )
        assert first.status_code == 201
        assert second.status_code == 201

        first_token = first.json()["access_token"]
        second_token = second.json()["access_token"]
        assert client.get("/risk-history").status_code == 401

        login = client.post(
            "/auth/login",
            json={
                "email": f"avery-{suffix}@example.test",
                "password": "StrongPassphrase1",
            },
        )
        assert login.status_code == 200
        assert client.post(
            "/auth/login",
            json={
                "email": f"avery-{suffix}@example.test",
                "password": "wrong-password",
            },
        ).status_code == 401

        with get_session() as session:
            session.add(
                PredictionHistory(
                    customer_id=first.json()["customer"]["id"],
                    predicted_probability=0.25,
                    risk_category="Medium",
                    model_version="test",
                    predicted_at="2026-01-01T00:00:00+00:00",
                    ecl=100.0,
                )
            )
            session.commit()

        first_history = client.get(
            "/risk-history",
            headers={"Authorization": f"Bearer {first_token}"},
        )
        second_history = client.get(
            "/risk-history",
            headers={"Authorization": f"Bearer {second_token}"},
        )
        assert len(first_history.json()["records"]) == 1
        assert second_history.json()["records"] == []

        with get_session() as session:
            customer_ids = [
                first.json()["customer"]["id"],
                second.json()["customer"]["id"],
            ]
            session.query(PredictionHistory).filter(
                PredictionHistory.customer_id.in_(customer_ids)
            ).delete(synchronize_session=False)
            session.query(CustomerAccount).filter(
                CustomerAccount.customer_id.in_(customer_ids)
            ).delete(synchronize_session=False)
            session.commit()


def test_admin_and_customer_roles_are_separate(monkeypatch) -> None:
    monkeypatch.setattr(api_module, "ADMIN_EMAIL", "portal-admin@example.test")
    monkeypatch.setattr(api_module, "ADMIN_PASSWORD", "StrongAdminPassphrase3")

    with TestClient(app) as client:
        admin_login = client.post(
            "/auth/login",
            json={
                "email": "portal-admin@example.test",
                "password": "StrongAdminPassphrase3",
            },
        )
        assert admin_login.status_code == 200
        assert admin_login.json()["customer"]["role"] == "admin"
        admin_headers = {
            "Authorization": f"Bearer {admin_login.json()['access_token']}"
        }
        assert client.get("/admin/overview", headers=admin_headers).status_code == 200

        customer_signup = client.post(
            "/auth/register",
            json={
                "display_name": "Role Test Customer",
                "email": f"role-{uuid4().hex}@example.test",
                "password": "StrongCustomerPassphrase4",
            },
        )
        assert customer_signup.status_code == 201
        customer_headers = {
            "Authorization": f"Bearer {customer_signup.json()['access_token']}"
        }
        assert client.get("/admin/overview", headers=customer_headers).status_code == 403
        assert client.get("/risk-history", headers=customer_headers).status_code == 200

        with get_session() as session:
            session.query(CustomerAccount).filter(
                CustomerAccount.email.like("role-%@example.test")
            ).delete(synchronize_session=False)
            session.commit()


def test_authenticated_customer_can_get_grounded_prediction() -> None:
    with TestClient(app) as client:
        email = f"prediction-{uuid4().hex}@example.test"
        registration = client.post(
            "/auth/register",
            json={
                "display_name": "Prediction Test Customer",
                "email": email,
                "password": "PredictionTestPassphrase5",
            },
        )
        assert registration.status_code == 201
        token = registration.json()["access_token"]
        customer_id = registration.json()["customer"]["id"]
        response = client.post(
            "/predict",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "loan_amnt": 12000,
                "term": "36 months",
                "int_rate": 12.5,
                "installment": 400,
                "grade": "B",
                "sub_grade": "B1",
                "emp_length": "5 years",
                "home_ownership": "RENT",
                "annual_inc": 60000,
                "verification_status": "Not Verified",
                "issue_d": "Jan-2018",
                "purpose": "debt_consolidation",
                "addr_state": "CA",
                "dti": 18,
                "delinq_2yrs": 0,
                "earliest_cr_line": "Jan-2010",
                "fico_range_low": 700,
                "fico_range_high": 704,
                "inq_last_6mths": 1,
                "open_acc": 10,
                "pub_rec": 0,
                "revol_bal": 12000,
                "revol_util": 45,
                "total_acc": 20,
            },
        )
        assert response.status_code == 200
        result = response.json()
        assert 0 <= result["probability_of_default"] <= 1
        assert result["risk_category"] in {"Low", "Medium", "High"}
        assert result["top_factors"]
        assert result["explanation_mode"] == "structured"

        with get_session() as session:
            session.query(PredictionHistory).filter(
                PredictionHistory.customer_id == customer_id
            ).delete(synchronize_session=False)
            session.query(CustomerAccount).filter(
                CustomerAccount.customer_id == customer_id
            ).delete(synchronize_session=False)
            session.commit()
