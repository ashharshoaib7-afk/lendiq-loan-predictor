# LendIQ — Smart Loan Underwriting & Credit Risk Platform

LendIQ is a production-ready, calibrated, explainable, and deployable loan prediction and underwriting web application designed from the perspective of a real consumer loan provider.

## Key Capabilities

- **Calibrated Monotonic ML Ensemble (`ROC-AUC 0.9061`, `KS 0.6569`, `Brier 0.0873`)**
  - Combines a **Monotonic `HistGradientBoostingClassifier`** (explicit domain constraints ensuring higher credit score, lower DTI, higher cash reserves, and fewer delinquencies *never* increase default risk) with a **Standardized Logistic Regression Scorecard** and **Platt probability calibration**.
  - Benchmarks against Random Forest, standalone HistGradientBoosting, and Logistic Regression on an identical held-out stratified split.
  - Excludes protected demographic attributes (`age`, `gender`, `race`, `marital_status`, `zip_code`) for fair-lending alignment.
- **Real Lender Policy & Risk-Based Pricing Engine**
  - Separates hard policy knockouts (max DTI, LTI cap, severe derogatory marks, unverified repayment source) from the ML default probability.
  - Quotes explainable **Risk-Based APR** (`Cost of Funds + Servicing + Annualized Expected Loss + Margin + Adjustments`).
  - Computes **Max Safe Loan Amount** (binary search within DTI & PD guardrails), exact **amortization schedule**, and **lender unit economics** (Expected Net Profit & ROI).
- **Explainability & Predictability**
  - Exact counterfactual **log-odds factor attribution** (ECOA / adverse-action style positive strengths and negative risk drivers).
  - Live **Actionable Improvement Tips** ("test this →") and **What-If Sensitivity Comparison** against a pinned baseline.
- **Underwriting Queue, Audit Trail & Batch CSV Scoring**
  - Persistent SQLite database (`data/lendiq.db`) with manual underwriter decision overrides and timestamped audit log.
  - Drag-and-drop **Batch CSV Scoring** (up to 500 rows) with template download and scored CSV export.
- **Model & Risk Lab**
  - Interactive **Approval Cutoff & Net Profit Simulator** backed by held-out test set P&L.
  - ROC curve, Calibration reliability curve, global permutation feature importance, score separation histogram, and automated **7/7 Monotonicity Verification Audit**.
- **Single-Container Deployment**
  - FastAPI serves both the REST API (`/api/*`) and the zero-build responsive fintech UI (`static/*`) from a single lightweight Python image.

## Quick Start (Local)

### Using `uv` (recommended)
```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
uv run python -m app.ml.train          # optional: pre-trained artifacts are already included
uv run uvicorn app.main:app --reload --port 8000
```

### Using standard `pip`
```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000** in your browser. Interactive OpenAPI docs are available at **http://localhost:8000/docs**.

## Deployment

### Docker / Docker Compose (Any VPS or Cloud)
```bash
docker compose up --build -d
```

### Render (One-Click Blueprint)
Push this repository to GitHub and connect it in Render — `render.yaml` automatically deploys the Docker container with `/api/health` checks.

### Railway / Fly.io / Google Cloud Run
```bash
# Example: Google Cloud Run
gcloud run deploy lendiq --source . --port 8000 --allow-unauthenticated
```

## Environment Variables

Copy `.env.example` to `.env` to customize lender risk appetite and pricing parameters:

| Variable | Default | Description |
| --- | --- | --- |
| `PORT` | `8000` | HTTP port |
| `LENDIQ_APPROVE_PD_THRESHOLD` | `0.14` | Default max PD for auto-approval |
| `LENDIQ_REVIEW_PD_THRESHOLD` | `0.26` | PD cutoff above which loans auto-decline |
| `LENDIQ_MAX_DTI_HARD_STOP` | `0.55` | Hard post-loan DTI knockout cap |
| `LENDIQ_COST_OF_FUNDS` | `0.0475` | Annualized funding cost rate |
| `LENDIQ_SERVICING_RATE` | `0.0125` | Annualized loan servicing cost |
| `LENDIQ_LGD` | `0.65` | Loss Given Default assumption |
| `LENDIQ_TARGET_MARGIN` | `0.0225` | Target net lending margin |
| `LENDIQ_DB_PATH` | `data/lendiq.db` | SQLite database file path |

## Running Tests

```bash
uv run pytest -v
```

## Note on Training Data

Because no proprietary bank loan tape is attached, `app/ml/train.py` generates a realistic, correlated 25,000-loan synthetic consumer credit dataset modeled on standard FICO/LendingClub distributions and economic relationships. You can swap `generate_credit_dataset()` with your own historical CSV tape (matching `RAW_INPUT_FIELDS` + `defaulted`) and re-run `python -m app.ml.train` to calibrate for your real portfolio.
