"""SQLite persistence layer for evaluated loan applications and audit history."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.config import settings


def _get_conn(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or settings.db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | None = None) -> None:
    conn = _get_conn(db_path)
    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS applications (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                applicant_name TEXT NOT NULL,
                age INTEGER DEFAULT 38,
                loan_amount REAL NOT NULL,
                loan_term_months INTEGER NOT NULL,
                loan_purpose TEXT NOT NULL,
                credit_score INTEGER NOT NULL,
                annual_income REAL NOT NULL,
                post_dti REAL NOT NULL,
                pd_value REAL NOT NULL,
                health_score INTEGER NOT NULL,
                risk_tier TEXT NOT NULL,
                apr_pct REAL NOT NULL,
                monthly_emi REAL NOT NULL,
                expected_net_profit REAL NOT NULL,
                system_decision TEXT NOT NULL,
                final_decision TEXT NOT NULL,
                reviewer TEXT DEFAULT '',
                notes TEXT DEFAULT '',
                input_json TEXT NOT NULL,
                result_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                application_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                detail TEXT NOT NULL,
                FOREIGN KEY (application_id) REFERENCES applications(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_app_created ON applications(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_app_decision ON applications(final_decision);
        """)
        # Safe in-place migration for existing databases created before `age` column existed
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(applications)").fetchall()}
        if "age" not in cols:
            conn.execute("ALTER TABLE applications ADD COLUMN age INTEGER DEFAULT 38")
        conn.commit()
    finally:
        conn.close()


def save_application(
    applicant_name: str,
    input_data: dict[str, Any],
    result_data: dict[str, Any],
    notes: str = "",
    created_at: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    app_id = f"LNQ-{uuid4().hex[:8].upper()}"
    now = created_at or datetime.now(timezone.utc).isoformat()
    decision = result_data["decision"]
    conn = _get_conn(db_path)
    try:
        conn.execute(
            """
            INSERT INTO applications (
                id, created_at, updated_at, applicant_name, age,
                loan_amount, loan_term_months, loan_purpose,
                credit_score, annual_income, post_dti,
                pd_value, health_score, risk_tier,
                apr_pct, monthly_emi, expected_net_profit,
                system_decision, final_decision, reviewer, notes,
                input_json, result_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                app_id,
                now,
                now,
                applicant_name,
                int(input_data.get("age", 38)),
                float(input_data["loan_amount"]),
                int(input_data["loan_term_months"]),
                str(input_data["loan_purpose"]),
                int(input_data["credit_score"]),
                float(input_data["annual_income"]),
                float(result_data["ratios"]["post_dti"]),
                float(result_data["pd"]),
                int(result_data["health_score"]),
                str(result_data["risk_tier"]["code"]),
                float(result_data["pricing"]["apr_pct"]),
                float(result_data["amortization"]["monthly_emi"]),
                float(result_data["unit_economics"]["expected_net_profit"]),
                decision,
                decision,
                "LendIQ Engine",
                notes,
                json.dumps(input_data),
                json.dumps(result_data),
            ),
        )
        conn.execute(
            """
            INSERT INTO audit_log (application_id, timestamp, actor, action, detail)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                app_id,
                now,
                "LendIQ Engine",
                "EVALUATED",
                f"Initial decision: {decision} (Tier {result_data['risk_tier']['code']}, PD {result_data['pd']*100:.1f}%)",
            ),
        )
        # Safe in-place migration for existing databases created before `age` column existed
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(applications)").fetchall()}
        if "age" not in cols:
            conn.execute("ALTER TABLE applications ADD COLUMN age INTEGER DEFAULT 38")
        conn.commit()
    finally:
        conn.close()
    return get_application(app_id, db_path) or {}


def _row_to_summary(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "applicant_name": row["applicant_name"],
        "age": row["age"] if "age" in row.keys() and row["age"] is not None else 38,
        "loan_amount": row["loan_amount"],
        "loan_term_months": row["loan_term_months"],
        "loan_purpose": row["loan_purpose"],
        "credit_score": row["credit_score"],
        "annual_income": row["annual_income"],
        "post_dti": row["post_dti"],
        "pd": row["pd_value"],
        "health_score": row["health_score"],
        "risk_tier": row["risk_tier"],
        "apr_pct": row["apr_pct"],
        "monthly_emi": row["monthly_emi"],
        "expected_net_profit": row["expected_net_profit"],
        "system_decision": row["system_decision"],
        "final_decision": row["final_decision"],
        "reviewer": row["reviewer"],
        "notes": row["notes"],
    }


def list_applications(
    decision: str | None = None,
    search: str | None = None,
    limit: int = 100,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    conn = _get_conn(db_path)
    try:
        clauses: list[str] = []
        params: list[Any] = []
        if decision and decision.upper() in {"APPROVED", "MANUAL_REVIEW", "DECLINED"}:
            clauses.append("final_decision = ?")
            params.append(decision.upper())
        if search and search.strip():
            like = f"%{search.strip()}%"
            clauses.append("(applicant_name LIKE ? OR id LIKE ? OR loan_purpose LIKE ?)")
            params.extend([like, like, like])
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(min(max(limit, 1), 500))
        rows = conn.execute(
            f"SELECT * FROM applications {where_sql} ORDER BY created_at DESC LIMIT ?",
            params,
        ).fetchall()
        return [_row_to_summary(r) for r in rows]
    finally:
        conn.close()


def get_application(app_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    conn = _get_conn(db_path)
    try:
        row = conn.execute("SELECT * FROM applications WHERE id = ?", (app_id,)).fetchone()
        if not row:
            return None
        audit_rows = conn.execute(
            "SELECT timestamp, actor, action, detail FROM audit_log WHERE application_id = ? ORDER BY id DESC",
            (app_id,),
        ).fetchall()
        item = _row_to_summary(row)
        item["input"] = json.loads(row["input_json"])
        item["result"] = json.loads(row["result_json"])
        item["audit_log"] = [dict(a) for a in audit_rows]
        return item
    finally:
        conn.close()


def update_application_status(
    app_id: str,
    decision: str,
    notes: str,
    reviewer: str,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    conn = _get_conn(db_path)
    try:
        existing = conn.execute("SELECT final_decision FROM applications WHERE id = ?", (app_id,)).fetchone()
        if not existing:
            return None
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "UPDATE applications SET final_decision = ?, notes = ?, reviewer = ?, updated_at = ? WHERE id = ?",
            (decision, notes, reviewer, now, app_id),
        )
        detail = f"Decision updated: {existing['final_decision']} → {decision}"
        if notes.strip():
            detail += f" · Note: {notes.strip()}"
        conn.execute(
            "INSERT INTO audit_log (application_id, timestamp, actor, action, detail) VALUES (?, ?, ?, ?, ?)",
            (app_id, now, reviewer, "OVERRIDE" if existing["final_decision"] != decision else "NOTE", detail),
        )
        # Safe in-place migration for existing databases created before `age` column existed
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(applications)").fetchall()}
        if "age" not in cols:
            conn.execute("ALTER TABLE applications ADD COLUMN age INTEGER DEFAULT 38")
        conn.commit()
    finally:
        conn.close()
    return get_application(app_id, db_path)


def delete_application(app_id: str, db_path: Path | None = None) -> bool:
    conn = _get_conn(db_path)
    try:
        conn.execute("DELETE FROM audit_log WHERE application_id = ?", (app_id,))
        cur = conn.execute("DELETE FROM applications WHERE id = ?", (app_id,))
        # Safe in-place migration for existing databases created before `age` column existed
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(applications)").fetchall()}
        if "age" not in cols:
            conn.execute("ALTER TABLE applications ADD COLUMN age INTEGER DEFAULT 38")
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def get_portfolio_summary(db_path: Path | None = None) -> dict[str, Any]:
    conn = _get_conn(db_path)
    try:
        rows = conn.execute("SELECT * FROM applications").fetchall()
        total = len(rows)
        if total == 0:
            return {
                "total_applications": 0,
                "approved_count": 0,
                "review_count": 0,
                "declined_count": 0,
                "approval_rate": 0.0,
                "total_requested_volume": 0.0,
                "approved_volume": 0.0,
                "avg_pd_approved": 0.0,
                "avg_apr_approved": 0.0,
                "expected_net_profit_approved": 0.0,
                "tier_breakdown": {},
            }

        approved = [r for r in rows if r["final_decision"] == "APPROVED"]
        review = [r for r in rows if r["final_decision"] == "MANUAL_REVIEW"]
        declined = [r for r in rows if r["final_decision"] == "DECLINED"]

        tier_counts: dict[str, int] = {}
        for r in rows:
            tier_counts[r["risk_tier"]] = tier_counts.get(r["risk_tier"], 0) + 1

        return {
            "total_applications": total,
            "approved_count": len(approved),
            "review_count": len(review),
            "declined_count": len(declined),
            "approval_rate": round(len(approved) / total, 4),
            "total_requested_volume": round(sum(r["loan_amount"] for r in rows), 2),
            "approved_volume": round(sum(r["loan_amount"] for r in approved), 2),
            "avg_pd_approved": round(sum(r["pd_value"] for r in approved) / len(approved), 4) if approved else 0.0,
            "avg_apr_approved": round(sum(r["apr_pct"] for r in approved) / len(approved), 2) if approved else 0.0,
            "expected_net_profit_approved": round(sum(r["expected_net_profit"] for r in approved), 2),
            "tier_breakdown": tier_counts,
        }
    finally:
        conn.close()


SAMPLE_SEED_APPLICANTS: list[dict[str, Any]] = [
    {
        "applicant_name": "Maya Lin", "age": 38,
        "annual_income": 98000, "coapplicant_annual_income": 38000,
        "employment_status": "employed", "employment_years": 8.5,
        "income_verified": True, "credit_score": 788, "credit_history_years": 14,
        "credit_utilization": 12, "open_credit_lines": 10, "delinquencies_2y": 0,
        "inquiries_6m": 0, "public_records": 0, "home_ownership": "mortgage",
        "property_area": "Semiurban", "education": "Graduate", "married": True, "dependents": "1",
        "monthly_debt_payments": 450, "liquid_savings": 68000, "loan_amount": 135000,
        "loan_term_months": 240, "loan_purpose": "home_loan", "has_cosigner": False,
        "notes": "Strong household income and semiurban collateral.",
    },
    {
        "applicant_name": "Jordan Patel", "age": 32,
        "annual_income": 64000, "coapplicant_annual_income": 22000,
        "employment_status": "employed", "employment_years": 4.2,
        "income_verified": True, "credit_score": 728, "credit_history_years": 8,
        "credit_utilization": 27, "open_credit_lines": 7, "delinquencies_2y": 0,
        "inquiries_6m": 1, "public_records": 0, "home_ownership": "mortgage",
        "property_area": "Semiurban", "education": "Graduate", "married": True, "dependents": "0",
        "monthly_debt_payments": 350, "liquid_savings": 28000, "loan_amount": 120000,
        "loan_term_months": 360, "loan_purpose": "home_loan", "has_cosigner": False,
        "notes": "Clean repayment profile matching median dataset benchmark.",
    },
    {
        "applicant_name": "Carlos Rivera", "age": 34,
        "annual_income": 54000, "coapplicant_annual_income": 0,
        "employment_status": "self_employed", "employment_years": 3.0,
        "income_verified": False, "credit_score": 655, "credit_history_years": 6.5,
        "credit_utilization": 54, "open_credit_lines": 6, "delinquencies_2y": 1,
        "inquiries_6m": 2, "public_records": 0, "home_ownership": "rent",
        "property_area": "Rural", "education": "Not Graduate", "married": False, "dependents": "2",
        "monthly_debt_payments": 520, "liquid_savings": 8400, "loan_amount": 150000,
        "loan_term_months": 360, "loan_purpose": "small_business", "has_cosigner": False,
        "notes": "Awaiting 2 years tax returns for self-employed income verification.",
    },
    {
        "applicant_name": "Elena Vance", "age": 37,
        "annual_income": 115000, "coapplicant_annual_income": 0,
        "employment_status": "employed", "employment_years": 6.0,
        "income_verified": True, "credit_score": 762, "credit_history_years": 11,
        "credit_utilization": 19, "open_credit_lines": 9, "delinquencies_2y": 0,
        "inquiries_6m": 1, "public_records": 0, "home_ownership": "own",
        "property_area": "Urban", "education": "Graduate", "married": False, "dependents": "0",
        "monthly_debt_payments": 400, "liquid_savings": 54000, "loan_amount": 145000,
        "loan_term_months": 180, "loan_purpose": "home_loan", "has_cosigner": False,
        "notes": "Short 15-year tenure with strong liquidity cushion.",
    },
    {
        "applicant_name": "Marcus Brooks", "age": 22,
        "annual_income": 32000, "coapplicant_annual_income": 0,
        "employment_status": "contract", "employment_years": 0.8,
        "income_verified": True, "credit_score": 565, "credit_history_years": 2,
        "credit_utilization": 82, "open_credit_lines": 4, "delinquencies_2y": 2,
        "inquiries_6m": 4, "public_records": 1, "home_ownership": "rent",
        "property_area": "Rural", "education": "Not Graduate", "married": False, "dependents": "1",
        "monthly_debt_payments": 620, "liquid_savings": 1800, "loan_amount": 160000,
        "loan_term_months": 360, "loan_purpose": "other", "has_cosigner": False,
        "notes": "Adverse credit history and high LTI leverage.",
    },
    {
        "applicant_name": "Priya Nair", "age": 35,
        "annual_income": 76000, "coapplicant_annual_income": 24000,
        "employment_status": "employed", "employment_years": 5.5,
        "income_verified": True, "credit_score": 688, "credit_history_years": 7.5,
        "credit_utilization": 40, "open_credit_lines": 8, "delinquencies_2y": 0,
        "inquiries_6m": 1, "public_records": 0, "home_ownership": "mortgage",
        "property_area": "Semiurban", "education": "Graduate", "married": True, "dependents": "1",
        "monthly_debt_payments": 480, "liquid_savings": 24000, "loan_amount": 140000,
        "loan_term_months": 300, "loan_purpose": "home_loan", "has_cosigner": False,
        "notes": "Dual-income household in semiurban area.",
    },
    {
        "applicant_name": "David Chen", "age": 64,
        "annual_income": 78000, "coapplicant_annual_income": 0,
        "employment_status": "retired", "employment_years": 0.0,
        "income_verified": True, "credit_score": 768, "credit_history_years": 26,
        "credit_utilization": 14, "open_credit_lines": 6, "delinquencies_2y": 0,
        "inquiries_6m": 0, "public_records": 0, "home_ownership": "own",
        "property_area": "Urban", "education": "Graduate", "married": True, "dependents": "0",
        "monthly_debt_payments": 250, "liquid_savings": 95000, "loan_amount": 95000,
        "loan_term_months": 120, "loan_purpose": "medical", "has_cosigner": False,
        "notes": "10-year term matures at age 74; pension & reserves verified.",
    },
    {
        "applicant_name": "Tessa Morgan", "age": 24,
        "annual_income": 44000, "coapplicant_annual_income": 18000,
        "employment_status": "employed", "employment_years": 1.8,
        "income_verified": True, "credit_score": 632, "credit_history_years": 3.5,
        "credit_utilization": 62, "open_credit_lines": 4, "delinquencies_2y": 1,
        "inquiries_6m": 3, "public_records": 0, "home_ownership": "rent",
        "property_area": "Urban", "education": "Graduate", "married": False, "dependents": "0",
        "monthly_debt_payments": 380, "liquid_savings": 6500, "loan_amount": 110000,
        "loan_term_months": 360, "loan_purpose": "home_loan", "has_cosigner": True,
        "notes": "Backed by qualified co-signer; borderline score.",
    },
]


def seed_demo_applications(evaluate_fn, db_path: Path | None = None) -> int:
    """Populate realistic sample underwriting queue on first boot only."""
    conn = _get_conn(db_path)
    try:
        count = conn.execute("SELECT COUNT(*) FROM applications").fetchone()[0]
    finally:
        conn.close()
    if count > 0:
        return 0

    now = datetime.now(timezone.utc)
    inserted = 0
    for i, item in enumerate(SAMPLE_SEED_APPLICANTS):
        name = item["applicant_name"]
        notes = item.get("notes", "")
        model_input = {k: v for k, v in item.items() if k not in {"applicant_name", "notes"}}
        result = evaluate_fn(model_input)
        ts = (now - timedelta(hours=i * 7 + 2)).isoformat()
        save_application(name, model_input, result, notes=notes, created_at=ts, db_path=db_path)
        inserted += 1
    return inserted
