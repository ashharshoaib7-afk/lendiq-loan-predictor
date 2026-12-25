"""FastAPI production server for LendIQ Smart Loan Underwriting & Credit Risk Platform."""

from __future__ import annotations

import csv
import io
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.config import settings
from app.database import (
    delete_application,
    get_application,
    get_portfolio_summary,
    init_db,
    list_applications,
    save_application,
    seed_demo_applications,
    update_application_status,
)
from app.ml.features import (
    ALLOWED_TERMS,
    EMPLOYMENT_STATUSES,
    HOME_OWNERSHIPS,
    LOAN_PURPOSES,
    compute_ratios_dict,
)
from app.ml.predictor import get_predictor
from app.policy import (
    build_amortization_schedule,
    compute_max_safe_loan,
    compute_unit_economics,
    make_underwriting_decision,
)
from app.schemas import LoanApplicationInput, StatusUpdateRequest


def evaluate_loan_application(
    model_input: dict[str, Any],
    approve_cutoff: float | None = None,
    review_cutoff: float | None = None,
) -> dict[str, Any]:
    """Run full ML + policy + pricing + explainability + economics pipeline."""
    predictor = get_predictor()
    ratios = compute_ratios_dict(model_input)
    scores = predictor.predict_components(model_input)
    pd_val = scores["pd"]
    health_score = predictor.pd_to_score(pd_val)

    decision_info = make_underwriting_decision(
        model_input, pd_val, ratios, approve_cutoff=approve_cutoff, review_cutoff=review_cutoff
    )
    pricing = calculate_pricing_bundle(model_input, pd_val)
    amort = build_amortization_schedule(
        float(model_input["loan_amount"]),
        pricing["apr"],
        int(model_input["loan_term_months"]),
    )
    economics = compute_unit_economics(
        float(model_input["loan_amount"]),
        pricing["apr"],
        int(model_input["loan_term_months"]),
        pd_val,
    )
    max_safe = compute_max_safe_loan(model_input, predictor, approve_cutoff=approve_cutoff)
    explain = predictor.explain(model_input, ratios)

    # Actual post-loan DTI using the quoted APR EMI across household income
    household_monthly = ratios.get("total_monthly_income", ratios["monthly_income"])
    actual_post_dti = (float(model_input["monthly_debt_payments"]) + amort["monthly_emi"]) / max(
        household_monthly, 1.0
    )
    ratios["quoted_post_dti"] = round(actual_post_dti, 4)

    return {
        "pd": round(pd_val, 4),
        "dataset_base_pd": scores["dataset_base_pd"],
        "approval_probability": round(1.0 - pd_val, 4),
        "health_score": health_score,
        "sub_models": {
            "histgb_pd": scores["pd_histgb"],
            "logistic_pd": scores["pd_logistic"],
            "rf_pd": scores["pd_random_forest"],
        },
        "expert_adjustments": scores["expert_adjustments"],
        **decision_info,
        "ratios": ratios,
        "pricing": pricing,
        "amortization": amort,
        "unit_economics": economics,
        "max_safe_loan": max_safe,
        "explainability": explain,
    }


def calculate_pricing_bundle(model_input: dict[str, Any], pd_val: float) -> dict[str, Any]:
    from app.policy import calculate_risk_based_apr

    return calculate_risk_based_apr(model_input, pd_val)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    # Warm up predictor singleton on boot
    get_predictor()
    seed_demo_applications(evaluate_loan_application)
    yield


app = FastAPI(
    title="LendIQ Smart Loan Predictor API",
    description="Calibrated, monotonic, explainable credit risk underwriting & pricing engine.",
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    predictor = get_predictor()
    return {
        "status": "ok",
        "version": __version__,
        "model_loaded": True,
        "model_name": predictor.metrics.get("model_name", "LendIQ Ensemble"),
        "roc_auc": predictor.metrics.get("production_metrics", {}).get("roc_auc"),
    }


@app.get("/api/config")
def get_ui_config() -> dict[str, Any]:
    """Return UI option lists, presets, and policy defaults."""
    return {
        "options": {
            "employment_statuses": EMPLOYMENT_STATUSES,
            "home_ownerships": HOME_OWNERSHIPS,
            "loan_purposes": LOAN_PURPOSES,
            "loan_terms": ALLOWED_TERMS,
        },
        "defaults": {
            "approve_pd_cutoff": settings.approve_pd_threshold,
            "review_pd_cutoff": settings.review_pd_threshold,
            "max_dti_hard_stop": settings.max_dti_hard_stop,
            "lgd": settings.lgd,
            "cost_of_funds": settings.cost_of_funds,
        },
        "presets": [
            {
                "id": "prime",
                "label": "Prime Home Loan",
                "badge": "Tier A+",
                "data": {
                    "applicant_name": "Alex Morgan", "age": 38,
                    "annual_income": 96000, "coapplicant_annual_income": 36000,
                    "employment_status": "employed", "employment_years": 8.0,
                    "income_verified": True, "credit_score": 785, "credit_history_years": 12.0,
                    "credit_utilization": 15.0, "open_credit_lines": 9, "delinquencies_2y": 0,
                    "inquiries_6m": 0, "public_records": 0, "home_ownership": "mortgage",
                    "property_area": "Semiurban", "education": "Graduate", "married": True, "dependents": "1",
                    "monthly_debt_payments": 450, "liquid_savings": 58000, "loan_amount": 135000,
                    "loan_term_months": 240, "loan_purpose": "home_loan", "has_cosigner": False,
                },
            },
            {
                "id": "consolidation",
                "label": "Dataset Median (360m)",
                "badge": "Balanced",
                "data": {
                    "applicant_name": "Samira Khan", "age": 34,
                    "annual_income": 56000, "coapplicant_annual_income": 18000,
                    "employment_status": "employed", "employment_years": 4.5,
                    "income_verified": True, "credit_score": 702, "credit_history_years": 8.0,
                    "credit_utilization": 34.0, "open_credit_lines": 7, "delinquencies_2y": 0,
                    "inquiries_6m": 1, "public_records": 0, "home_ownership": "mortgage",
                    "property_area": "Semiurban", "education": "Graduate", "married": True, "dependents": "0",
                    "monthly_debt_payments": 400, "liquid_savings": 22000, "loan_amount": 128000,
                    "loan_term_months": 360, "loan_purpose": "home_loan", "has_cosigner": False,
                },
            },
            {
                "id": "senior_retiree",
                "label": "Senior Borrower (64y)",
                "badge": "Horizon",
                "data": {
                    "applicant_name": "Arthur Hayes", "age": 64,
                    "annual_income": 74000, "coapplicant_annual_income": 0,
                    "employment_status": "retired", "employment_years": 0.0,
                    "income_verified": True, "credit_score": 752, "credit_history_years": 28.0,
                    "credit_utilization": 18.0, "open_credit_lines": 6, "delinquencies_2y": 0,
                    "inquiries_6m": 0, "public_records": 0, "home_ownership": "own",
                    "property_area": "Urban", "education": "Graduate", "married": True, "dependents": "0",
                    "monthly_debt_payments": 300, "liquid_savings": 48000, "loan_amount": 120000,
                    "loan_term_months": 180, "loan_purpose": "home_loan", "has_cosigner": False,
                },
            },
            {
                "id": "borderline",
                "label": "Self-Employed Rural",
                "badge": "Review",
                "data": {
                    "applicant_name": "Devon Reyes", "age": 29,
                    "annual_income": 46000, "coapplicant_annual_income": 0,
                    "employment_status": "self_employed", "employment_years": 1.5,
                    "income_verified": False, "credit_score": 645, "credit_history_years": 4.5,
                    "credit_utilization": 56.0, "open_credit_lines": 6, "delinquencies_2y": 1,
                    "inquiries_6m": 2, "public_records": 0, "home_ownership": "rent",
                    "property_area": "Rural", "education": "Not Graduate", "married": False, "dependents": "2",
                    "monthly_debt_payments": 480, "liquid_savings": 7500, "loan_amount": 155000,
                    "loan_term_months": 360, "loan_purpose": "small_business", "has_cosigner": False,
                },
            },
            {
                "id": "high_risk",
                "label": "Young Adverse Credit",
                "badge": "Decline",
                "data": {
                    "applicant_name": "Chris Taylor", "age": 21,
                    "annual_income": 32000, "coapplicant_annual_income": 0,
                    "employment_status": "contract", "employment_years": 0.5,
                    "income_verified": False, "credit_score": 555, "credit_history_years": 1.5,
                    "credit_utilization": 84.0, "open_credit_lines": 4, "delinquencies_2y": 2,
                    "inquiries_6m": 4, "public_records": 1, "home_ownership": "rent",
                    "property_area": "Rural", "education": "Not Graduate", "married": False, "dependents": "1",
                    "monthly_debt_payments": 650, "liquid_savings": 1200, "loan_amount": 160000,
                    "loan_term_months": 360, "loan_purpose": "other", "has_cosigner": False,
                },
            },
        ],
    }


@app.post("/api/predict")
def predict_loan(payload: LoanApplicationInput) -> dict[str, Any]:
    """Score a loan application instantly without saving to portfolio DB."""
    result = evaluate_loan_application(
        payload.to_model_dict(),
        approve_cutoff=payload.approve_pd_cutoff,
        review_cutoff=payload.review_pd_cutoff,
    )
    return {
        "applicant_name": payload.applicant_name,
        "input": payload.to_model_dict(),
        **result,
    }


@app.post("/api/applications", status_code=201)
def create_application(payload: LoanApplicationInput) -> dict[str, Any]:
    """Evaluate and persist a loan application in the underwriting queue."""
    model_input = payload.to_model_dict()
    result = evaluate_loan_application(
        model_input,
        approve_cutoff=payload.approve_pd_cutoff,
        review_cutoff=payload.review_pd_cutoff,
    )
    return save_application(payload.applicant_name, model_input, result, notes=payload.notes)


@app.get("/api/applications")
def get_applications(
    decision: str | None = Query(default=None),
    search: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    return {
        "summary": get_portfolio_summary(),
        "items": list_applications(decision=decision, search=search, limit=limit),
    }


@app.get("/api/applications/{app_id}")
def get_application_detail(app_id: str) -> dict[str, Any]:
    item = get_application(app_id)
    if not item:
        raise HTTPException(status_code=404, detail="Application not found.")
    return item


@app.patch("/api/applications/{app_id}/status")
def patch_application_status(app_id: str, body: StatusUpdateRequest) -> dict[str, Any]:
    updated = update_application_status(app_id, body.decision, body.notes, body.reviewer)
    if not updated:
        raise HTTPException(status_code=404, detail="Application not found.")
    return updated


@app.delete("/api/applications/{app_id}")
def remove_application(app_id: str) -> dict[str, bool]:
    deleted = delete_application(app_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Application not found.")
    return {"deleted": True}


@app.get("/api/model/metrics")
def get_model_metrics() -> dict[str, Any]:
    """Return full model validation card, curves, monotonicity audit & threshold simulation."""
    predictor = get_predictor()
    if not predictor.metrics:
        raise HTTPException(status_code=404, detail="Model metrics file not found.")
    return predictor.metrics


@app.get("/api/batch/template")
def download_batch_template() -> StreamingResponse:
    headers = [
        "applicant_name", "age", "annual_income", "employment_status", "employment_years",
        "income_verified", "credit_score", "credit_history_years", "credit_utilization",
        "open_credit_lines", "delinquencies_2y", "inquiries_6m", "public_records",
        "home_ownership", "monthly_debt_payments", "liquid_savings", "loan_amount",
        "loan_term_months", "loan_purpose", "has_cosigner",
    ]
    sample_rows = [
        ["Ava Bennett", 42, 118000, "employed", 7, "true", 765, 11, 18, 9, 0, 1, 0, "mortgage", 1400, 38000, 22000, 36, "home_improvement", "false"],
        ["Noah Carter", 32, 64000, "self_employed", 3, "false", 652, 5, 58, 6, 1, 2, 0, "rent", 1100, 7000, 18000, 48, "debt_consolidation", "false"],
        ["Liam Foster", 23, 42000, "contract", 1, "false", 575, 2.5, 84, 4, 2, 4, 1, "rent", 1250, 1200, 20000, 60, "small_business", "false"],
    ]
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    writer.writerows(sample_rows)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=lendiq_batch_template.csv"},
    )


def _to_bool(val: Any) -> bool:
    return str(val).strip().lower() in {"1", "true", "yes", "y", "t"}


@app.post("/api/batch/score")
async def batch_score_csv(
    file: UploadFile = File(...),
    approve_pd_cutoff: float = Query(default=settings.approve_pd_threshold, ge=0.05, le=0.60),
) -> dict[str, Any]:
    """Score up to 500 loan applications from an uploaded CSV in one request."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    content = await file.read()
    try:
        text = content.decode("utf-8-sig")
        df = pd.read_csv(io.StringIO(text))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to parse CSV: {exc}") from exc

    if len(df) == 0:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains no rows.")
    if len(df) > 1000:
        raise HTTPException(status_code=400, detail="Batch limit is 1,000 rows per upload.")

    is_raw_dataset_fmt = "ApplicantIncome" in df.columns and "LoanAmount" in df.columns
    if not is_raw_dataset_fmt:
        required = {"annual_income", "credit_score", "loan_amount"}
        missing = sorted(required - set(df.columns))
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required column(s): {', '.join(missing)} (also supports raw ApplicantIncome/LoanAmount CSV format)",
            )

    predictor = get_predictor()
    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    review_cut = max(approve_pd_cutoff + 0.14, settings.review_pd_threshold)

    for idx, row in df.iterrows():
        try:
            if is_raw_dataset_fmt:
                app_inc_m = float(row["ApplicantIncome"]) if pd.notna(row["ApplicantIncome"]) else 3812.5
                co_inc_m = float(row["CoapplicantIncome"]) if ("CoapplicantIncome" in df.columns and pd.notna(row["CoapplicantIncome"])) else 0.0
                loan_k = float(row["LoanAmount"]) if pd.notna(row["LoanAmount"]) else 128.0
                term_m = int(float(row["Loan_Amount_Term"])) if ("Loan_Amount_Term" in df.columns and pd.notna(row["Loan_Amount_Term"])) else 360
                ch_raw = row.get("Credit_History", 1.0)
                ch_val = 1.0 if pd.isna(ch_raw) else float(ch_raw)
                se_str = str(row.get("Self_Employed", "No")).strip().lower()
                area_str = str(row.get("Property_Area", "Semiurban")).strip()
                edu_str = str(row.get("Education", "Graduate")).strip()
                mar_str = str(row.get("Married", "Yes")).strip().lower()
                dep_str = str(row.get("Dependents", "0")).strip() if pd.notna(row.get("Dependents")) else "0"
                payload = LoanApplicationInput(
                    applicant_name=str(row.get("Loan_ID", f"Row {idx + 1}")),
                    age=int(float(row["age"])) if ("age" in df.columns and pd.notna(row["age"])) else 38,
                    annual_income=max(3000.0, app_inc_m * 12.0),
                    coapplicant_annual_income=max(0.0, co_inc_m * 12.0),
                    employment_status="self_employed" if se_str == "yes" else "employed",
                    employment_years=4.0,
                    credit_score=720 if ch_val >= 1.0 else 560,
                    property_area="Semiurban" if area_str.lower().startswith("semi") else ("Urban" if area_str.lower().startswith("urb") else "Rural"),
                    education="Graduate" if edu_str.lower().startswith("grad") else "Not Graduate",
                    married=mar_str == "yes",
                    dependents=dep_str if dep_str in {"0", "1", "2", "3+"} else "3+",
                    monthly_debt_payments=400.0,
                    liquid_savings=20000.0,
                    loan_amount=max(1000.0, loan_k * 1000.0),
                    loan_term_months=min(480, max(12, term_m)),
                    loan_purpose="home_loan",
                )
            else:
                payload = LoanApplicationInput(
                    applicant_name=str(row.get("applicant_name", f"Row {idx + 1}")),
                    age=int(float(row.get("age", 36))),
                    annual_income=float(row["annual_income"]),
                    coapplicant_annual_income=float(row.get("coapplicant_annual_income", 0)),
                    employment_status=str(row.get("employment_status", "employed")).strip().lower(),
                    employment_years=float(row.get("employment_years", 4.0)),
                    income_verified=_to_bool(row.get("income_verified", True)),
                    credit_score=int(float(row["credit_score"])),
                    credit_history_years=float(row.get("credit_history_years", 7.0)),
                    credit_utilization=float(row.get("credit_utilization", 30.0)),
                    open_credit_lines=int(float(row.get("open_credit_lines", 7))),
                    delinquencies_2y=int(float(row.get("delinquencies_2y", 0))),
                    inquiries_6m=int(float(row.get("inquiries_6m", 1))),
                    public_records=int(float(row.get("public_records", 0))),
                    home_ownership=str(row.get("home_ownership", "mortgage")).strip().lower(),
                    property_area=str(row.get("property_area", "Semiurban")).strip(),
                    education=str(row.get("education", "Graduate")).strip(),
                    married=_to_bool(row.get("married", True)),
                    dependents=str(row.get("dependents", "0")).strip(),
                    monthly_debt_payments=float(row.get("monthly_debt_payments", 400.0)),
                    liquid_savings=float(row.get("liquid_savings", 20000)),
                    loan_amount=float(row["loan_amount"]),
                    loan_term_months=int(float(row.get("loan_term_months", 360))),
                    loan_purpose=str(row.get("loan_purpose", "home_loan")).strip().lower(),
                    has_cosigner=_to_bool(row.get("has_cosigner", False)),
                )
            m = payload.to_model_dict()
            ratios = compute_ratios_dict(m)
            pd_val = float(predictor.predict_proba_df(pd.DataFrame([m]))[0])
            dec = make_underwriting_decision(m, pd_val, ratios, approve_cutoff=approve_pd_cutoff, review_cutoff=review_cut)
            pricing = calculate_pricing_bundle(m, pd_val)
            econ = compute_unit_economics(m["loan_amount"], pricing["apr"], m["loan_term_months"], pd_val)
            results.append({
                "row": int(idx + 1),
                "applicant_name": payload.applicant_name,
                "age": payload.age,
                "credit_score": payload.credit_score,
                "annual_income": payload.annual_income,
                "loan_amount": payload.loan_amount,
                "loan_term_months": payload.loan_term_months,
                "post_dti": ratios["post_dti"],
                "pd": round(pd_val, 4),
                "health_score": predictor.pd_to_score(pd_val),
                "risk_tier": dec["risk_tier"]["code"],
                "decision": dec["decision"],
                "apr_pct": pricing["apr_pct"],
                "expected_net_profit": econ["expected_net_profit"],
                "reason": dec["decision_summary"],
            })
        except Exception as exc:
            errors.append({"row": int(idx + 1), "error": str(exc)})

    summary = {
        "scored": len(results),
        "errors": len(errors),
        "approved": sum(1 for r in results if r["decision"] == "APPROVED"),
        "manual_review": sum(1 for r in results if r["decision"] == "MANUAL_REVIEW"),
        "declined": sum(1 for r in results if r["decision"] == "DECLINED"),
        "approved_volume": round(sum(r["loan_amount"] for r in results if r["decision"] == "APPROVED"), 2),
        "expected_net_profit": round(sum(r["expected_net_profit"] for r in results if r["decision"] == "APPROVED"), 2),
    }
    return {"summary": summary, "results": results, "errors": errors}


# Serve static frontend assets (single-container production deployment)
static_dir = settings.static_dir
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/")
def serve_spa() -> FileResponse:
    index_path = static_dir / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=503, detail="Frontend assets not found.")
    return FileResponse(str(index_path))
