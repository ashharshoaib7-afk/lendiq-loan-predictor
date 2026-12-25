"""Configuration & lender policy defaults loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    port: int = int(os.getenv("PORT", "8000"))
    host: str = os.getenv("HOST", "0.0.0.0")
    db_path: Path = Path(os.getenv("LENDIQ_DB_PATH", str(BASE_DIR / "data" / "lendiq.db")))
    artifacts_dir: Path = Path(os.getenv("LENDIQ_ARTIFACTS_DIR", str(BASE_DIR / "artifacts")))
    static_dir: Path = BASE_DIR / "static"

    # Underwriting thresholds (PD = calibrated adverse/rejection probability on real dataset)
    approve_pd_threshold: float = float(os.getenv("LENDIQ_APPROVE_PD_THRESHOLD", "0.24"))
    review_pd_threshold: float = float(os.getenv("LENDIQ_REVIEW_PD_THRESHOLD", "0.46"))
    max_dti_hard_stop: float = float(os.getenv("LENDIQ_MAX_DTI_HARD_STOP", "0.58"))

    # Risk-based pricing parameters (annualized)
    cost_of_funds: float = float(os.getenv("LENDIQ_COST_OF_FUNDS", "0.0475"))
    servicing_rate: float = float(os.getenv("LENDIQ_SERVICING_RATE", "0.0125"))
    lgd: float = float(os.getenv("LENDIQ_LGD", "0.45"))  # Lower LGD reflecting housing/collateralized dataset mix
    target_margin: float = float(os.getenv("LENDIQ_TARGET_MARGIN", "0.0200"))
    min_apr: float = 0.0599
    max_apr: float = 0.3599

    # Benchmark rate used strictly inside leak-free ratio feature engineering
    benchmark_apr: float = 0.095


settings = Settings()
