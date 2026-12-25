"""Hybrid Real-Data ML + Transparent 5-Factor Expert Inference Engine.

Core probability comes directly from the calibrated ensemble trained on the user's
real 614-row dataset (`data/loan_prediction_dataset.csv`). On top of those exact
log-odds, a small, strictly monotonic, fully disclosed underwriting adjustment
layer refines continuous Credit Score (300–850), Age & Maturity Horizon, Employment
Tenure, and Debt/Liquidity signals that are binary or absent in the raw CSV.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from app.config import settings
from app.ml.features import (
    ATTRIBUTION_GROUPS,
    REFERENCE_APPLICANT,
    compute_ratios_dict,
    engineer_from_api,
)


def _safe_logit(p: float | np.ndarray) -> float | np.ndarray:
    return logit(np.clip(p, 1e-4, 1.0 - 1e-4))


def _expert_log_odds_adjustment(app: dict[str, Any], ratios: dict[str, float]) -> dict[str, float]:
    """Compute small, monotonic, transparent log-odds adjustments for continuous/absent fields."""
    # 1. Continuous Credit Score refinement (CSV only had binary Credit_History 0/1)
    cs = float(app.get("credit_score", 700))
    if cs >= 620:
        score_adj = float(np.clip((695.0 - cs) * 0.0055, -0.85, 0.42))
    else:
        score_adj = float(np.clip((620.0 - cs) * 0.0045, 0.0, 1.05))
    util = float(app.get("credit_utilization", 30.0))
    if util > 45.0:
        score_adj += float(np.clip((util - 45.0) * 0.007, 0.0, 0.40))
    delinq = int(app.get("delinquencies_2y", 0))
    if delinq > 0:
        score_adj += float(min(delinq * 0.22, 0.85))
    pub_rec = int(app.get("public_records", 0))
    if pub_rec > 0:
        score_adj += float(min(pub_rec * 0.35, 1.0))

    # 2. Age & Loan Maturity Horizon refinement (CSV has no Age column)
    age = float(app.get("age", 38))
    term_years = float(app.get("loan_term_months", 360)) / 12.0
    maturity_age = age + term_years
    age_adj = 0.0
    if age < 26:
        age_adj += float(np.clip(0.068 * (26.0 - age), 0.0, 0.55))
    if maturity_age > 65.0:
        over = maturity_age - 65.0
        age_adj += float(np.clip(0.072 * over + 0.0055 * max(0.0, over - 5.0) ** 2, 0.0, 3.60))

    # 3. Employment Status & Tenure refinement (augments CSV's binary Self_Employed)
    emp_status = str(app.get("employment_status", "employed")).lower()
    emp_years = float(app.get("employment_years", 3.0))
    emp_adj = 0.0
    if emp_status == "unemployed":
        emp_adj += 1.15
    elif emp_status == "contract":
        emp_adj += 0.20
    elif emp_status == "retired":
        emp_adj += 0.08
    # Tenure stability (strictly monotonic: longer tenure never raises risk)
    if emp_status in {"employed", "self_employed", "contract"}:
        if emp_years < 1.5:
            emp_adj += (1.5 - emp_years) * 0.14
        elif emp_years >= 3.0:
            emp_adj -= min((emp_years - 2.0) * 0.038, 0.32)

    # 4. External Debt & Cash Reserves safeguard + extreme EMI-to-income check
    post_dti = float(ratios.get("post_dti", 0.30))
    reserves = float(ratios.get("months_of_reserves", 4.0))
    liq_adj = 0.0
    if post_dti > 0.45:
        liq_adj += float(np.clip((post_dti - 0.45) * 1.9, 0.0, 1.25))
    if reserves >= 6.0:
        liq_adj -= float(np.clip(0.11 * math.log1p(min(reserves - 5.0, 20.0)), 0.0, 0.34))
    elif reserves < 1.5:
        liq_adj += 0.20

    # Extra affordability safeguard for very high loan/income stress beyond dataset bulk
    pti = float(ratios.get("payment_to_income", 0.25))
    if pti > 0.50:
        liq_adj += float(np.clip((pti - 0.50) * 1.8, 0.0, 1.0))

    total = score_adj + age_adj + emp_adj + liq_adj
    return {
        "credit_score_adj": round(score_adj, 4),
        "age_maturity_adj": round(age_adj, 4),
        "employment_adj": round(emp_adj, 4),
        "debt_liquidity_adj": round(liq_adj, 4),
        "total_adj": round(total, 4),
    }


def _format_reason_detail(group_key: str, app: dict[str, Any], ratios: dict[str, float]) -> str:
    if group_key == "credit_score":
        s = int(app.get("credit_score", 700))
        ch = "Meets guidelines (1)" if (s >= 620 and int(app.get("public_records", 0)) == 0 and int(app.get("delinquencies_2y", 0)) <= 2) else "Adverse (0)"
        return f"Score {s} → Credit_History {ch} · {float(app.get('credit_utilization', 30)):.0f}% util"
    if group_key == "age_maturity":
        age = int(app.get("age", 38))
        mat = float(ratios.get("age_at_maturity", age + float(app.get("loan_term_months", 360)) / 12.0))
        if age < 18:
            return f"Age {age} (below minimum legal borrowing age of 18)"
        if mat > 80:
            return f"Age {age} → matures at {mat:.1f} yrs (exceeds 80-yr policy cap)"
        if mat > 65:
            return f"Age {age} → matures at {mat:.1f} yrs (past retirement age 65)"
        if age < 26:
            return f"Age {age} → matures at {mat:.1f} yrs (early-career borrower)"
        return f"Age {age} → matures at {mat:.1f} yrs (prime repayment horizon)"
    if group_key == "employment":
        st = str(app.get("employment_status", "employed")).replace("_", " ").title()
        se = "Yes" if str(app.get("employment_status", "")).lower() in {"self_employed", "contract"} else "No"
        return f"{st} (Self_Employed={se}) · {float(app.get('employment_years', 3)):.1f} yrs tenure"
    if group_key == "loan_amount_burden":
        return (
            f"${float(app.get('loan_amount', 0)):,.0f} principal · LTI {ratios['loan_to_income']:.2f}× · "
            f"EMI/Inc {ratios['payment_to_income']*100:.1f}%"
        )
    if group_key == "tenure_horizon":
        tm = int(app.get("loan_term_months", 360))
        return f"{tm} months ({tm / 12:.1f} yrs) · matures at age {ratios['age_at_maturity']:.1f}"
    if group_key == "income_coapp":
        tot = ratios.get("total_monthly_income", ratios["monthly_income"]) * 12
        co = float(app.get("coapplicant_annual_income", 0))
        return f"${tot:,.0f}/yr household income" + (f" (incl. ${co:,.0f} co-app)" if co > 0 else "")
    if group_key == "property_profile":
        return (
            f"{app.get('property_area', 'Semiurban')} · {app.get('education', 'Graduate')} · "
            f"{'Married' if app.get('married', True) else 'Single'} · {app.get('dependents', '0')} dep."
        )
    if group_key == "debt_liquidity":
        return (
            f"Post-DTI {ratios['post_dti']*100:.1f}% · "
            f"${float(app.get('liquid_savings', 0)):,.0f} cash ({ratios['months_of_reserves']:.1f} mo runway)"
        )
    return ""


class LoanPredictor:
    """Thread-safe singleton around the real-data calibrated ensemble + 5-factor layer."""

    def __init__(self, artifacts_dir: Path | None = None) -> None:
        self.artifacts_dir = artifacts_dir or settings.artifacts_dir
        bundle_path = self.artifacts_dir / "model_bundle.joblib"
        metrics_path = self.artifacts_dir / "metrics.json"

        if not bundle_path.exists():
            raise FileNotFoundError(
                f"Model artifacts not found at {bundle_path}. Run `python -m app.ml.train` first."
            )

        self.bundle: dict[str, Any] = joblib.load(bundle_path)
        self.lr = self.bundle["lr_pipeline"]
        self.hgb = self.bundle["hgb_model"]
        self.rf = self.bundle["rf_pipeline"]
        w = self.bundle["weights"]
        self.w_lr: float = float(w["lr"])
        self.w_hgb: float = float(w["hgb"])
        self.w_rf: float = float(w["rf"])
        self.platt_a: float = float(self.bundle["platt"]["a"])
        self.platt_b: float = float(self.bundle["platt"]["b"])
        self.num_cols: list[str] = self.bundle["model_numeric_features"]
        self.lin_cols: list[str] = self.bundle["linear_features"]
        self.base_default_rate: float = float(self.bundle["base_default_rate"])
        self.reference: dict[str, Any] = dict(self.bundle.get("reference_applicant", REFERENCE_APPLICANT))

        self.metrics: dict[str, Any] = {}
        if metrics_path.exists():
            self.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

        self.reference_pd: float = float(self.predict_components(self.reference)["pd"])

    def _raw_dataset_probs_batch(self, records: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        feat = engineer_from_api(records)
        p_lr = self.lr.predict_proba(feat[self.lin_cols])[:, 1]
        p_hgb = self.hgb.predict_proba(feat[self.num_cols])[:, 1]
        p_rf = self.rf.predict_proba(feat[self.lin_cols])[:, 1]
        raw_blend = self.w_lr * p_lr + self.w_hgb * p_hgb + self.w_rf * p_rf
        cal_base = np.clip(expit(self.platt_a * _safe_logit(raw_blend) + self.platt_b), 0.004, 0.990)
        return cal_base, p_lr, p_hgb, p_rf

    def predict_proba_df(self, df: pd.DataFrame) -> np.ndarray:
        """Predict final adjusted risk probability for a batch DataFrame of API applicant dicts."""
        records = df.to_dict(orient="records")
        cal_base, _, _, _ = self._raw_dataset_probs_batch(records)
        final = np.empty(len(records), dtype=float)
        for i, rec in enumerate(records):
            ratios = compute_ratios_dict(rec)
            adj = _expert_log_odds_adjustment(rec, ratios)["total_adj"]
            final[i] = float(np.clip(expit(_safe_logit(cal_base[i]) + adj), 0.003, 0.992))
        return final

    def predict_components(self, applicant: dict[str, Any]) -> dict[str, Any]:
        """Return both the pure 614-row real-dataset ML score AND the final 5-factor adjusted score."""
        cal_base, p_lr, p_hgb, p_rf = self._raw_dataset_probs_batch([applicant])
        base_pd = float(cal_base[0])
        ratios = compute_ratios_dict(applicant)
        adj = _expert_log_odds_adjustment(applicant, ratios)
        final_pd = float(np.clip(expit(_safe_logit(base_pd) + adj["total_adj"]), 0.003, 0.992))

        return {
            "pd": final_pd,
            "dataset_base_pd": round(base_pd, 4),
            "pd_logistic": round(float(p_lr[0]), 4),
            "pd_histgb": round(float(p_hgb[0]), 4),
            "pd_random_forest": round(float(p_rf[0]), 4),
            "expert_adjustments": adj,
            "approval_prob": 1.0 - final_pd,
        }

    def explain(self, applicant: dict[str, Any], ratios: dict[str, float]) -> dict[str, Any]:
        """Exact counterfactual log-odds attribution across the 8 underwriting factor groups."""
        rows = [applicant]
        for grp in ATTRIBUTION_GROUPS:
            mod = dict(applicant)
            for f in grp["fields"]:
                mod[f] = self.reference[f]
            rows.append(mod)

        probs = self.predict_proba_df(pd.DataFrame(rows))
        app_pd = float(probs[0])
        app_lo = float(_safe_logit(app_pd))

        factors: list[dict[str, Any]] = []
        for idx, grp in enumerate(ATTRIBUTION_GROUPS, start=1):
            base_pd = float(probs[idx])
            base_lo = float(_safe_logit(base_pd))
            delta_risk_lo = app_lo - base_lo
            pd_delta = app_pd - base_pd
            score_points = round(-delta_risk_lo * 40.0, 1)

            factors.append({
                "key": grp["key"],
                "label": grp["label"],
                "description": grp["description"],
                "detail": _format_reason_detail(grp["key"], applicant, ratios),
                "direction": "positive" if delta_risk_lo < -0.02 else "negative" if delta_risk_lo > 0.02 else "neutral",
                "log_odds_impact": round(delta_risk_lo, 4),
                "pd_delta_pct": round(pd_delta * 100.0, 2),
                "score_points": score_points,
            })

        factors_sorted = sorted(factors, key=lambda x: abs(x["log_odds_impact"]), reverse=True)
        top_positive = [f for f in factors_sorted if f["direction"] == "positive"][:4]
        top_negative = [f for f in factors_sorted if f["direction"] == "negative"][:4]
        tips = self._build_actionable_tips(applicant, app_pd)

        # Dedicated 5-factor spotlight summary for the user's priority signals
        by_key = {f["key"]: f for f in factors}
        priority_5 = [
            {"id": "age", "name": "Age & Maturity", "value": f"{int(applicant.get('age', 38))}y → {ratios['age_at_maturity']:.0f}y", "impact_pts": by_key["age_maturity"]["score_points"], "direction": by_key["age_maturity"]["direction"]},
            {"id": "credit", "name": "Credit Score", "value": f"{int(applicant.get('credit_score', 700))}", "impact_pts": by_key["credit_score"]["score_points"], "direction": by_key["credit_score"]["direction"]},
            {"id": "employment", "name": "Employment", "value": f"{str(applicant.get('employment_status','employed')).replace('_',' ').title()} ({float(applicant.get('employment_years',0)):.0f}y)", "impact_pts": by_key["employment"]["score_points"], "direction": by_key["employment"]["direction"]},
            {"id": "amount", "name": "Loan Amount", "value": f"${float(applicant.get('loan_amount',0))/1000:.0f}k", "impact_pts": by_key["loan_amount_burden"]["score_points"], "direction": by_key["loan_amount_burden"]["direction"]},
            {"id": "tenure", "name": "Tenure", "value": f"{int(applicant.get('loan_term_months',360))} mo", "impact_pts": by_key["tenure_horizon"]["score_points"], "direction": by_key["tenure_horizon"]["direction"]},
        ]

        return {
            "reference_pd": round(self.reference_pd, 4),
            "applicant_pd": round(app_pd, 4),
            "factors": factors_sorted,
            "priority_factors": priority_5,
            "top_positive": top_positive,
            "top_negative": top_negative,
            "improvement_tips": tips,
        }

    def _build_actionable_tips(self, applicant: dict[str, Any], current_pd: float) -> list[dict[str, Any]]:
        scenarios: list[tuple[str, str, dict[str, Any]]] = []

        cs = int(applicant.get("credit_score", 700))
        if cs < 760:
            s = dict(applicant)
            target = max(650, min(810, cs + 50))
            s["credit_score"] = target
            scenarios.append((f"score_{target}", f"Improve credit score to {target}", s))

        loan_amt = float(applicant.get("loan_amount", 128000))
        if loan_amt > 25000:
            s = dict(applicant)
            reduced = max(15000.0, round(loan_amt * 0.78 / 1000.0) * 1000.0)
            s["loan_amount"] = reduced
            scenarios.append(("lower_loan", f"Reduce loan request to ${reduced:,.0f} (-22%)", s))

        age = float(applicant.get("age", 38))
        term = int(applicant.get("loan_term_months", 360))
        if age + term / 12.0 > 68 and term > 60:
            shorter = 180 if term >= 240 else 120 if term >= 180 else 60
            s = dict(applicant)
            s["loan_term_months"] = shorter
            scenarios.append((f"shorten_term_{shorter}", f"Shorten tenure to {shorter} mo (matures age {age + shorter/12:.0f})", s))

        if float(applicant.get("coapplicant_annual_income", 0)) <= 0 and not applicant.get("has_cosigner"):
            s = dict(applicant)
            s["has_cosigner"] = True
            scenarios.append(("add_cosigner", "Add a qualified co-applicant / co-signer", s))

        if float(applicant.get("credit_utilization", 30)) > 35:
            s = dict(applicant)
            s["credit_utilization"] = 25.0
            scenarios.append(("util_25", "Lower revolving utilization to 25%", s))

        if float(applicant.get("liquid_savings", 0)) < 30000:
            s = dict(applicant)
            s["liquid_savings"] = float(applicant.get("liquid_savings", 0)) + 20000.0
            scenarios.append(("build_savings", f"Increase cash reserves to ${s['liquid_savings']:,.0f}", s))

        if not scenarios:
            return []

        new_pds = self.predict_proba_df(pd.DataFrame([s for _, _, s in scenarios]))
        tips: list[dict[str, Any]] = []
        for (key, title, _), new_pd in zip(scenarios, new_pds):
            delta = float(current_pd - new_pd)
            if delta >= 0.008:
                tips.append({
                    "key": key,
                    "title": title,
                    "new_pd": round(float(new_pd), 4),
                    "pd_reduction_pct": round(delta * 100.0, 2),
                    "approval_gain_pct": round(delta * 100.0, 2),
                })

        tips.sort(key=lambda t: t["pd_reduction_pct"], reverse=True)
        return tips[:4]

    def pd_to_score(self, pd_value: float) -> int:
        """Convert calibrated adverse-risk PD into an intuitive 0–100 LendIQ Health Score."""
        lo = float(_safe_logit(1.0 - np.clip(pd_value, 0.003, 0.992)))
        score = 52.0 + lo * 13.5
        return int(np.clip(round(score), 1, 99))


_predictor_instance: LoanPredictor | None = None


def get_predictor() -> LoanPredictor:
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = LoanPredictor()
    return _predictor_instance
