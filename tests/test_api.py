"""Automated API, ML accuracy, monotonicity, real-dataset, age & batch scoring tests."""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.ml.predictor import get_predictor

PRIME_APP = {
    "applicant_name": "Test Prime",
    "age": 38,
    "annual_income": 96000,
    "coapplicant_annual_income": 36000,
    "employment_status": "employed",
    "employment_years": 8.0,
    "income_verified": True,
    "credit_score": 785,
    "credit_history_years": 12.0,
    "credit_utilization": 15.0,
    "open_credit_lines": 9,
    "delinquencies_2y": 0,
    "inquiries_6m": 0,
    "public_records": 0,
    "home_ownership": "mortgage",
    "property_area": "Semiurban",
    "education": "Graduate",
    "married": True,
    "dependents": "0",
    "monthly_debt_payments": 400,
    "liquid_savings": 58000,
    "loan_amount": 130000,
    "loan_term_months": 240,
    "loan_purpose": "home_loan",
    "has_cosigner": False,
}

RISKY_APP = {
    **PRIME_APP,
    "applicant_name": "Test Risky",
    "age": 21,
    "annual_income": 30000,
    "coapplicant_annual_income": 0,
    "employment_status": "contract",
    "employment_years": 0.5,
    "income_verified": False,
    "credit_score": 555,
    "credit_history_years": 1.5,
    "credit_utilization": 85.0,
    "delinquencies_2y": 2,
    "inquiries_6m": 4,
    "public_records": 1,
    "home_ownership": "rent",
    "property_area": "Rural",
    "education": "Not Graduate",
    "married": False,
    "dependents": "2",
    "monthly_debt_payments": 650,
    "liquid_savings": 1200,
    "loan_amount": 165000,
    "loan_term_months": 360,
    "loan_purpose": "other",
}


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory):
    from app import database

    test_db = tmp_path_factory.mktemp("db") / "test.db"
    database.init_db(test_db)
    with TestClient(app) as c:
        yield c


def test_health_and_spa(client: TestClient):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["roc_auc"] >= 0.74  # real 614-row benchmark

    spa = client.get("/")
    assert spa.status_code == 200
    assert "LendIQ" in spa.text


def test_real_dataset_metadata_and_quality():
    pred = get_predictor()
    ds = pred.metrics["dataset"]
    assert ds["total_samples"] == 614
    assert "Gender" in ds["fair_lending_excluded"]
    prod = pred.metrics["production_metrics"]
    assert prod["roc_auc"] >= 0.75
    assert prod["brier_score"] <= 0.16
    assert pred.metrics["monotonicity_audit"]["all_passed"] is True


def test_prime_vs_risky_prediction_and_5_factors(client: TestClient):
    p = client.post("/api/predict", json=PRIME_APP).json()
    k = client.post("/api/predict", json=RISKY_APP).json()

    assert p["decision"] == "APPROVED"
    assert p["pd"] < 0.16
    assert "dataset_base_pd" in p
    assert len(p["explainability"]["priority_factors"]) == 5
    assert k["decision"] == "DECLINED"
    assert k["pd"] > p["pd"] + 0.50
    assert k["pricing"]["apr_pct"] > p["pricing"]["apr_pct"]
    assert p["health_score"] > k["health_score"]


def test_priority_factor_monotonicity(client: TestClient):
    # Credit score
    pd_low_cs = client.post("/api/predict", json={**PRIME_APP, "credit_score": 580}).json()["pd"]
    pd_mid_cs = client.post("/api/predict", json={**PRIME_APP, "credit_score": 660}).json()["pd"]
    pd_hi_cs = client.post("/api/predict", json={**PRIME_APP, "credit_score": 800}).json()["pd"]
    assert pd_hi_cs < pd_mid_cs < pd_low_cs

    # Employment tenure
    pd_new = client.post("/api/predict", json={**PRIME_APP, "employment_years": 0.3}).json()["pd"]
    pd_vet = client.post("/api/predict", json={**PRIME_APP, "employment_years": 10.0}).json()["pd"]
    assert pd_vet < pd_new

    # Loan amount
    pd_small = client.post("/api/predict", json={**PRIME_APP, "loan_amount": 60000}).json()["pd"]
    pd_big = client.post("/api/predict", json={**PRIME_APP, "loan_amount": 320000}).json()["pd"]
    assert pd_small < pd_big


def test_age_eligibility_and_maturity_tenure_rules(client: TestClient):
    underage = {**PRIME_APP, "age": 17, "credit_history_years": 0.5, "employment_years": 0.5}
    r_under = client.post("/api/predict", json=underage).json()
    assert r_under["decision"] == "DECLINED"
    assert any(f["code"] == "UNDERAGE" for f in r_under["policy_flags"])

    # 60y + 360m (30 yrs) = matures at 90 > 80 cap -> declined!
    over_mat = {**PRIME_APP, "age": 60, "loan_term_months": 360}
    r_over = client.post("/api/predict", json=over_mat).json()
    assert r_over["decision"] == "DECLINED"
    assert any(f["code"] == "MATURITY_AGE_LIMIT" for f in r_over["policy_flags"])

    # Shorter tenure (120m = 10 yrs) matures at 70 -> much lower risk than 300m (matures at 85)
    pd_short = client.post("/api/predict", json={**PRIME_APP, "age": 60, "loan_term_months": 120}).json()["pd"]
    pd_long = client.post("/api/predict", json={**PRIME_APP, "age": 60, "loan_term_months": 300}).json()["pd"]
    assert pd_short < pd_long


def test_batch_supports_raw_dataset_csv_format(client: TestClient):
    raw_csv = (
        "Loan_ID,Gender,Married,Dependents,Education,Self_Employed,ApplicantIncome,CoapplicantIncome,"
        "LoanAmount,Loan_Amount_Term,Credit_History,Property_Area\n"
        "LP009001,Male,Yes,0,Graduate,No,6500,2500,120,360,1,Semiurban\n"
        "LP009002,Female,No,2,Not Graduate,Yes,2200,0,160,360,0,Rural\n"
    )
    r = client.post(
        "/api/batch/score",
        files={"file": ("raw_loans.csv", io.BytesIO(raw_csv.encode("utf-8")), "text/csv")},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["summary"]["scored"] == 2
    assert body["results"][0]["decision"] == "APPROVED"
    assert body["results"][1]["decision"] == "DECLINED"


def test_application_crud_and_override(client: TestClient):
    created = client.post("/api/applications", json={**PRIME_APP, "applicant_name": "CRUD Tester"})
    assert created.status_code == 201
    app_id = created.json()["id"]

    fetched = client.get(f"/api/applications/{app_id}")
    assert fetched.status_code == 200
    patched = client.patch(
        f"/api/applications/{app_id}/status",
        json={"decision": "MANUAL_REVIEW", "notes": "Verify payslips", "reviewer": "QA Officer"},
    )
    assert patched.status_code == 200
    assert patched.json()["final_decision"] == "MANUAL_REVIEW"
    assert client.delete(f"/api/applications/{app_id}").status_code == 200
