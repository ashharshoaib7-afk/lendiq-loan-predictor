"""Pydantic v2 request and response schemas for LendIQ Real-Data API."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

EmploymentStatus = Literal["employed", "self_employed", "contract", "retired", "unemployed"]
HomeOwnership = Literal["own", "mortgage", "rent", "other"]
PropertyArea = Literal["Semiurban", "Urban", "Rural"]
EducationLevel = Literal["Graduate", "Not Graduate"]
DependentsLevel = Literal["0", "1", "2", "3+"]
LoanPurpose = Literal[
    "home_loan",
    "debt_consolidation",
    "home_improvement",
    "auto",
    "education",
    "medical",
    "small_business",
    "major_purchase",
    "other",
]
DecisionCode = Literal["APPROVED", "MANUAL_REVIEW", "DECLINED"]


class LoanApplicationInput(BaseModel):
    applicant_name: str = Field(default="Applicant", max_length=120, description="Display name (never used by ML model)")
    age: int = Field(default=36, ge=16, le=95, description="Applicant age in years (policy enforces 18+ and maturity ≤ 80)")
    annual_income: float = Field(..., ge=3_000, le=5_000_000, description="Primary applicant annual gross income")
    coapplicant_annual_income: float = Field(default=0.0, ge=0, le=5_000_000, description="Co-applicant annual gross income")
    employment_status: EmploymentStatus = Field(default="employed")
    employment_years: float = Field(default=4.0, ge=0, le=50)
    income_verified: bool = Field(default=True)
    credit_score: int = Field(..., ge=300, le=850, description="Credit score (maps to dataset Credit_History + smooth adjustment)")
    credit_history_years: float = Field(default=7.0, ge=0, le=55)
    credit_utilization: float = Field(default=30.0, ge=0, le=100, description="Revolving credit utilization %")
    open_credit_lines: int = Field(default=7, ge=0, le=50)
    delinquencies_2y: int = Field(default=0, ge=0, le=15)
    inquiries_6m: int = Field(default=1, ge=0, le=15)
    public_records: int = Field(default=0, ge=0, le=6)
    home_ownership: HomeOwnership = Field(default="mortgage")
    property_area: PropertyArea = Field(default="Semiurban")
    education: EducationLevel = Field(default="Graduate")
    married: bool = Field(default=True)
    dependents: DependentsLevel = Field(default="0")
    monthly_debt_payments: float = Field(default=400.0, ge=0, le=100_000, description="Existing recurring monthly debt payments")
    liquid_savings: float = Field(default=20_000, ge=0, le=10_000_000)
    loan_amount: float = Field(..., ge=1_000, le=1_000_000)
    loan_term_months: int = Field(default=360, ge=12, le=480, description="Loan tenure in months (12 to 480)")
    loan_purpose: LoanPurpose = Field(default="home_loan")
    has_cosigner: bool = Field(default=False)

    approve_pd_cutoff: Optional[float] = Field(default=None, ge=0.05, le=0.60)
    review_pd_cutoff: Optional[float] = Field(default=None, ge=0.12, le=0.75)
    notes: str = Field(default="", max_length=1000)

    @field_validator("applicant_name")
    @classmethod
    def clean_name(cls, v: str) -> str:
        s = v.strip()
        return s or "Applicant"

    def to_model_dict(self) -> dict:
        return self.model_dump(exclude={"applicant_name", "approve_pd_cutoff", "review_pd_cutoff", "notes"})


class StatusUpdateRequest(BaseModel):
    decision: DecisionCode
    notes: str = Field(default="", max_length=1000)
    reviewer: str = Field(default="Senior Underwriter", max_length=80)
