"""Lender Credit Policy, Risk-Based Pricing, Amortization & Unit Economics Engine.

Cleanly separates auditable lender policy guardrails from the ML default probability model.
"""

from __future__ import annotations

import math
from typing import Any

from app.config import settings


def calculate_monthly_emi(principal: float, annual_apr: float, term_months: int) -> float:
    """Exact monthly amortizing installment."""
    if term_months <= 0:
        return principal
    r = annual_apr / 12.0
    if r <= 1e-9:
        return principal / term_months
    factor = (1.0 + r) ** term_months
    return principal * (r * factor) / (factor - 1.0)


def build_amortization_schedule(principal: float, annual_apr: float, term_months: int) -> dict[str, Any]:
    """Generate monthly and annual summary amortization schedule."""
    emi = calculate_monthly_emi(principal, annual_apr, term_months)
    r = annual_apr / 12.0
    balance = principal
    total_interest = 0.0
    monthly_rows: list[dict[str, float | int]] = []
    annual_map: dict[int, dict[str, float | int]] = {}

    for m in range(1, term_months + 1):
        interest = balance * r
        principal_paid = min(balance, emi - interest)
        if m == term_months:
            principal_paid = balance
            payment = principal_paid + interest
        else:
            payment = emi
        balance = max(0.0, balance - principal_paid)
        total_interest += interest

        monthly_rows.append({
            "month": m,
            "payment": round(payment, 2),
            "principal": round(principal_paid, 2),
            "interest": round(interest, 2),
            "balance": round(balance, 2),
        })

        yr = math.ceil(m / 12)
        if yr not in annual_map:
            annual_map[yr] = {
                "year": yr,
                "principal": 0.0,
                "interest": 0.0,
                "total_paid": 0.0,
                "ending_balance": 0.0,
            }
        annual_map[yr]["principal"] += principal_paid
        annual_map[yr]["interest"] += interest
        annual_map[yr]["total_paid"] += payment
        annual_map[yr]["ending_balance"] = balance

    annual_summary = [
        {
            "year": int(v["year"]),
            "principal": round(float(v["principal"]), 2),
            "interest": round(float(v["interest"]), 2),
            "total_paid": round(float(v["total_paid"]), 2),
            "ending_balance": round(float(v["ending_balance"]), 2),
        }
        for v in sorted(annual_map.values(), key=lambda x: x["year"])
    ]

    return {
        "monthly_emi": round(emi, 2),
        "total_payments": round(principal + total_interest, 2),
        "total_interest": round(total_interest, 2),
        "annual_summary": annual_summary,
        "monthly_schedule": monthly_rows,
    }


def risk_tier_from_pd(pd_value: float) -> dict[str, str]:
    if pd_value < 0.09:
        return {"code": "A+", "label": "Super Prime", "color": "emerald"}
    if pd_value < 0.16:
        return {"code": "A", "label": "Prime", "color": "emerald"}
    if pd_value < 0.24:
        return {"code": "B", "label": "Near Prime", "color": "teal"}
    if pd_value < 0.35:
        return {"code": "C", "label": "Standard", "color": "amber"}
    if pd_value < 0.48:
        return {"code": "D", "label": "Subprime", "color": "orange"}
    return {"code": "F", "label": "High Risk", "color": "rose"}


def calculate_risk_based_apr(applicant: dict[str, Any], pd_value: float) -> dict[str, Any]:
    """Compute transparent, explainable Risk-Based Pricing APR."""
    term_years = max(float(applicant["loan_term_months"]) / 12.0, 0.5)
    # Annualized probability of default from cumulative term PD
    annual_pd = 1.0 - (1.0 - min(max(pd_value, 0.001), 0.95)) ** (1.0 / term_years)
    expected_loss_rate = annual_pd * settings.lgd

    purpose_adj_map = {
        "auto": -0.006,
        "home_improvement": -0.004,
        "education": -0.002,
        "major_purchase": 0.0,
        "debt_consolidation": 0.002,
        "medical": 0.002,
        "other": 0.006,
        "small_business": 0.012,
    }
    purpose_adj = purpose_adj_map.get(str(applicant["loan_purpose"]).lower(), 0.0)
    cosigner_adj = -0.005 if applicant.get("has_cosigner") else 0.0
    # Cap long-term mortgage/installment duration spread realistically (max +1.50%)
    term_adj = min(0.015, max(0.0, (term_years - 3.0) * 0.0008))
    # Extra capital buffer for higher-risk tiers
    tier_buffer = 0.008 if pd_value >= 0.14 else 0.003 if pd_value >= 0.085 else 0.0

    raw_apr = (
        settings.cost_of_funds
        + settings.servicing_rate
        + expected_loss_rate
        + settings.target_margin
        + tier_buffer
        + purpose_adj
        + cosigner_adj
        + term_adj
    )
    final_apr = min(max(raw_apr, settings.min_apr), settings.max_apr)

    return {
        "apr": round(final_apr, 4),
        "apr_pct": round(final_apr * 100.0, 2),
        "components_pct": {
            "cost_of_funds": round(settings.cost_of_funds * 100.0, 2),
            "servicing": round(settings.servicing_rate * 100.0, 2),
            "expected_loss": round(expected_loss_rate * 100.0, 2),
            "margin_and_buffer": round((settings.target_margin + tier_buffer) * 100.0, 2),
            "adjustments": round((purpose_adj + cosigner_adj + term_adj) * 100.0, 2),
        },
    }


def check_policy_knockouts(applicant: dict[str, Any], ratios: dict[str, float]) -> list[dict[str, str]]:
    """Hard lender policy guardrails independent of ML probability."""
    knockouts: list[dict[str, str]] = []
    has_co = bool(applicant.get("has_cosigner"))
    age = int(applicant.get("age", 38))
    term_years = float(applicant["loan_term_months"]) / 12.0
    age_at_maturity = age + term_years

    # Legal age of majority (strictly required for binding credit contract)
    if age < 18:
        knockouts.append({
            "code": "UNDERAGE",
            "title": "Below Legal Borrowing Age",
            "message": f"Applicant age ({age}) is below the minimum legal age of 18 required to execute a loan agreement.",
            "severity": "decline",
        })

    # Unsecured maturity-age policy ceiling
    if age >= 18 and age_at_maturity > 80:
        knockouts.append({
            "code": "MATURITY_AGE_LIMIT",
            "title": "Exceeds Maximum Maturity Age",
            "message": f"Loan matures at age {age_at_maturity:.1f} (policy cap: 80 yrs). Shorten the term or add a qualified co-signer.",
            "severity": "decline",
        })
    elif age >= 18 and age_at_maturity > 72 and not has_co and ratios["months_of_reserves"] < 6.0:
        knockouts.append({
            "code": "MATURITY_AGE_REVIEW",
            "title": "Retirement Horizon Review",
            "message": f"Loan matures at age {age_at_maturity:.1f} with under 6 months reserves. Verify pension/retirement income continuity.",
            "severity": "review",
        })

    # Plausibility / fraud-data integrity checks
    if age >= 18 and float(applicant["credit_history_years"]) > (age - 17):
        knockouts.append({
            "code": "HISTORY_AGE_MISMATCH",
            "title": "Credit History Plausibility Check",
            "message": f"{applicant['credit_history_years']} yrs credit history exceeds plausible maximum for age {age}.",
            "severity": "review",
        })
    if age >= 18 and float(applicant["employment_years"]) > (age - 14):
        knockouts.append({
            "code": "TENURE_AGE_MISMATCH",
            "title": "Employment Tenure Plausibility Check",
            "message": f"{applicant['employment_years']} yrs employment tenure appears inconsistent with age {age}.",
            "severity": "review",
        })

    dti_limit = settings.max_dti_hard_stop + (0.05 if has_co else 0.0)
    if ratios["post_dti"] > dti_limit:
        knockouts.append({
            "code": "MAX_DTI",
            "title": "Excessive Debt-to-Income",
            "message": f"Post-loan DTI of {ratios['post_dti']*100:.1f}% exceeds hard policy cap of {dti_limit*100:.0f}%.",
            "severity": "decline",
        })

    if applicant["employment_status"] == "unemployed" and not has_co and ratios["months_of_reserves"] < 6.0:
        knockouts.append({
            "code": "NO_INCOME_SOURCE",
            "title": "Unverified Repayment Source",
            "message": "Unemployed applicant requires a co-signer or at least 6 months of post-loan liquid reserves.",
            "severity": "decline",
        })

    if ratios["loan_to_income"] > 6.5:
        knockouts.append({
            "code": "MAX_LTI",
            "title": "Loan-to-Income Cap Exceeded",
            "message": f"Requested loan is {ratios['loan_to_income']:.2f}× household annual income (policy cap: 6.50×).",
            "severity": "decline",
        })

    if int(applicant["public_records"]) >= 2 and int(applicant["credit_score"]) < 620:
        knockouts.append({
            "code": "SEVERE_DEROGATORY",
            "title": "Multiple Public Records",
            "message": "Two or more public records paired with a credit score below 620 triggers policy decline.",
            "severity": "decline",
        })

    if int(applicant["delinquencies_2y"]) >= 4:
        knockouts.append({
            "code": "CHRONIC_DELINQUENCY",
            "title": "Recent Delinquency Limit",
            "message": f"{applicant['delinquencies_2y']} delinquencies in the past 24 months exceeds the maximum of 3.",
            "severity": "decline",
        })

    # Soft review flags
    if not applicant["income_verified"] and float(applicant["loan_amount"]) >= 100000:
        knockouts.append({
            "code": "VERIFY_INCOME",
            "title": "Income Verification Required",
            "message": "Loans of $100,000+ require documented income verification before final funding.",
            "severity": "review",
        })

    if float(applicant["loan_amount"]) >= 300000:
        knockouts.append({
            "code": "LARGE_EXPOSURE",
            "title": "Senior Underwriter Sign-Off",
            "message": "Exposures of $300,000+ require secondary manual review.",
            "severity": "review",
        })

    return knockouts


def compute_unit_economics(principal: float, apr: float, term_months: int, pd_value: float) -> dict[str, float]:
    """Expected lender P&L on this loan."""
    term_years = max(term_months / 12.0, 0.25)
    amort = build_amortization_schedule(principal, apr, term_months)
    total_interest = amort["total_interest"]

    # Average outstanding balance factor
    avg_bal_factor = 0.56
    funding_cost = principal * settings.cost_of_funds * avg_bal_factor * term_years
    servicing_cost = principal * settings.servicing_rate * avg_bal_factor * term_years
    expected_credit_loss = principal * settings.lgd * pd_value

    net_expected_profit = total_interest - funding_cost - servicing_cost - expected_credit_loss
    return {
        "expected_interest_revenue": round(total_interest, 2),
        "funding_cost": round(funding_cost, 2),
        "servicing_cost": round(servicing_cost, 2),
        "expected_credit_loss": round(expected_credit_loss, 2),
        "expected_net_profit": round(net_expected_profit, 2),
        "expected_roi_pct": round((net_expected_profit / max(principal, 1.0)) * 100.0, 2),
    }


def compute_max_safe_loan(applicant: dict[str, Any], predictor, approve_cutoff: float | None = None) -> float:
    """Binary-search the largest loan (rounded to $500) satisfying DTI cap & PD threshold."""
    import pandas as pd

    cutoff = approve_cutoff if approve_cutoff is not None else settings.approve_pd_threshold
    monthly_income = (float(applicant["annual_income"]) + float(applicant.get("coapplicant_annual_income", 0.0))) / 12.0
    max_total_debt = monthly_income * 0.45  # mortgage/installment safe post-DTI target
    debt_room = max(0.0, max_total_debt - float(applicant["monthly_debt_payments"]))
    if debt_room < 40.0:
        return 0.0

    # Upper bound from cash flow & LTI cap
    r = settings.benchmark_apr / 12.0
    n = int(applicant["loan_term_months"])
    pv_factor = (1.0 - (1.0 + r) ** (-n)) / r if r > 0 else float(n)
    dti_max_principal = debt_room * pv_factor
    lti_max_principal = (monthly_income * 12.0) * 5.0
    hi = min(750_000.0, dti_max_principal, lti_max_principal)
    lo = 1000.0

    if hi < lo:
        return 0.0

    # Quick check if even $1,000 passes
    probe = dict(applicant)
    probe["loan_amount"] = lo
    if float(predictor.predict_proba_df(pd.DataFrame([probe]))[0]) >= cutoff:
        return 0.0

    best = lo
    for _ in range(14):
        mid = (lo + hi) / 2.0
        probe["loan_amount"] = mid
        pd_mid = float(predictor.predict_proba_df(pd.DataFrame([probe]))[0])
        if pd_mid < cutoff:
            best = mid
            lo = mid
        else:
            hi = mid

    return float(math.floor(best / 500.0) * 500.0)


def make_underwriting_decision(
    applicant: dict[str, Any],
    pd_value: float,
    ratios: dict[str, float],
    approve_cutoff: float | None = None,
    review_cutoff: float | None = None,
) -> dict[str, Any]:
    """Combine ML PD + hard policy checks into an auditable lender decision."""
    app_cut = approve_cutoff if approve_cutoff is not None else settings.approve_pd_threshold
    rev_cut = review_cutoff if review_cutoff is not None else max(app_cut + 0.08, settings.review_pd_threshold)

    tier = risk_tier_from_pd(pd_value)
    knockouts = check_policy_knockouts(applicant, ratios)
    hard_declines = [k for k in knockouts if k["severity"] == "decline"]
    review_flags = [k for k in knockouts if k["severity"] == "review"]

    if hard_declines:
        decision = "DECLINED"
        summary = f"Declined by policy rule: {hard_declines[0]['title']}."
    elif pd_value >= rev_cut:
        decision = "DECLINED"
        summary = f"Estimated default risk ({pd_value*100:.1f}%) exceeds underwriting decline cutoff ({rev_cut*100:.0f}%)."
    elif pd_value >= app_cut or review_flags:
        decision = "MANUAL_REVIEW"
        if review_flags and pd_value < app_cut:
            summary = f"Eligible on credit score, routed to underwriter review: {review_flags[0]['title']}."
        else:
            summary = (
                f"Borderline risk profile (PD {pd_value*100:.1f}%). Consider counter-offer, "
                f"lower loan amount, income verification, or co-signer."
            )
    else:
        decision = "APPROVED"
        summary = f"Auto-approved in Risk Tier {tier['code']} ({tier['label']}) with {pd_value*100:.1f}% estimated default risk."

    return {
        "decision": decision,
        "decision_summary": summary,
        "risk_tier": tier,
        "policy_flags": knockouts,
        "thresholds": {
            "approve_pd_cutoff": round(app_cut, 3),
            "review_pd_cutoff": round(rev_cut, 3),
        },
    }
