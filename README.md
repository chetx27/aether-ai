# AETHER — Intelligent Predictive Maintenance & Failure Intelligence System

**AETHER** is an end-to-end predictive maintenance and Remaining Useful Life (RUL) intelligence system built around the **NASA C-MAPSS** turbofan engine degradation dataset (`FD001`–`FD004`).

> **Status:** Project scaffolding & Phase 1 environment setup complete. ML pipelines, backend API, and frontend dashboard are organized as modular stubs ready for implementation.

---

## Project Structure

```text
aether-ai/
├── .github/workflows/       # CI/CD workflows
├── artifacts/               # Saved models, scalers, and evaluation outputs (git-ignored)
├── backend/
│   ├── app/
│   │   ├── api/             # FastAPI route handlers
│   │   ├── core/            # App settings, logging, security
│   │   ├── database/        # SQLAlchemy & Alembic setup
│   │   ├── schemas/         # Pydantic request/response models
│   │   └── services/        # Inference & telemetry services
│   └── tests/               # Backend test suite
├── configs/
│   └── base.yaml            # Base experiment, dataset, splitting, sequence, and MLflow config
├── data/
│   ├── raw/                 # Raw NASA C-MAPSS datasets (git-ignored)
│   └── processed/           # Processed feature tables & sequences (git-ignored)
├── docs/                    # Architecture & design documentation
├── frontend/
│   └── src/
│       ├── components/      # Reusable UI components
│       ├── hooks/           # Custom React hooks
│       ├── pages/           # Application views
│       ├── services/        # API client services
│       └── types/           # TypeScript definitions
├── ml/
│   ├── anomaly_detection/   # Unsupervised & health-index anomaly detectors
│   ├── baselines/           # Classical ML baselines (e.g., XGBoost, scikit-learn)
│   ├── data/                # C-MAPSS ingestion & validation
│   ├── deep_learning/       # PyTorch sequence models
│   ├── drift/               # Data & concept drift monitoring
│   ├── evaluation/          # RUL metrics (RMSE, NASA scoring, calibration)
│   ├── experiments/         # MLflow experiment runners
│   ├── explainability/      # SHAP & feature attribution
│   ├── features/            # Rolling, spectral, and degradation feature engineering
│   ├── preprocessing/       # Causal windowing & normalization
│   ├── tests/               # ML & environment verification tests
│   └── uncertainty/         # Conformal / uncertainty estimation
├── notebooks/               # Exploratory analysis & prototyping
├── scripts/                 # Utility & CLI scripts
├── .env.example             # Environment variable template
├── .gitignore               # Git ignore rules
├── pyproject.toml           # Project metadata, dependencies, pytest/ruff/mypy config
└── requirements.txt         # Pinned dependency ranges
```

---

## Tech Stack

- **Python:** `>=3.11, <3.13`
- **ML & Deep Learning:** `numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `torch`, `shap`, `joblib`, `pyarrow`
- **Experiment Tracking & Config:** `mlflow`, `pyyaml`, `pydantic`, `pydantic-settings`
- **Backend & Database:** `fastapi`, `uvicorn[standard]`, `sqlalchemy`, `alembic`, `psycopg[binary]`
- **Visualization:** `matplotlib`, `seaborn`
- **Quality & Testing:** `pytest`, `pytest-cov`, `httpx`, `ruff`, `mypy`

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/hithaishini04/aether-ai.git
cd aether-ai
```

### 2. Create a Python 3.11+ virtual environment & install dependencies

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

Alternatively, install directly from `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` to match your local PostgreSQL, MLflow, backend, and frontend settings. Never commit `.env` or real credentials.

---

## Configuration

Default pipeline parameters live in [`configs/base.yaml`](configs/base.yaml):

- **Dataset:** NASA C-MAPSS subsets `FD001`–`FD004` (default `FD001`, `rul_cap: 125`)
- **Splitting:** Group-aware splitting on `unit_number` (`val_size: 0.20`, `calibration_size: 0.15`)
- **Sequence Windowing:** Causal sliding windows (`window_length: 30`, `stride: 1`, `causal: true`)
- **MLflow Tracking:** Local SQLite store (`sqlite:///./mlflow.db`) under experiment prefix `aether`

---

## Testing & Code Quality

Run the test suite, linter, and type checker from the project root:

```bash
pytest
ruff check .
mypy ml backend
```
