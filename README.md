# Calorie Burn Prediction Engine

![CI](https://github.com/Dev2809Verma/Calories-Burnt-Fitness-Tracker-Prediction/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

An end-to-end machine learning application that predicts calories burnt during a workout from physiological and exercise metrics. It includes a reproducible training and experiment-tracking pipeline (`train.py` + MLflow), a FastAPI inference service with Pydantic validation and audit logging (`app.py`), an interactive web UI (`static/index.html`), automated pytest checks, Docker containerization, and GitHub Actions CI.

---

## Features

- **Reproducible ML Training Pipeline (`train.py`)**: Cleans workout data, engineers `Age_Group` features, scales inputs with `StandardScaler`, and trains a `RandomForestRegressor`.
- **Experiment Tracking & Diagnostics**: Logs hyperparameters, evaluation metrics (`RMSE`, `MAE`), and an `Actual vs. Predicted Calories` scatter plot to MLflow (`sqlite:///mlflow.db`).
- **FastAPI Inference API (`app.py`)**: Exposes `/health` and `/predict` endpoints with strict Pydantic input bounds, actionable workout feedback tips, and JSON-lines prediction audit logging (`logs/predictions.log`).
- **Interactive Web UI (`static/index.html`)**: Served directly at `/` by FastAPI for real-time calorie burn estimation.
- **Automated Testing & CI**: `pytest` suite covering health checks, UI serving, `422` schema validation, and domain monotonicity, executed automatically on every push/PR via `.github/workflows/ci.yml`.
- **Containerized Serving**: Lightweight `Dockerfile` built on `python:3.11-slim` using `requirements-serve.txt`.

---

## Project Structure

```text
.
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions CI (train + pytest)
├── data/
│   └── Fitness.csv             # Workout & physiological dataset (1,000 records)
├── model/
│   ├── model.joblib            # Serialized StandardScaler + RandomForestRegressor
│   └── actual_vs_predicted.png # Evaluation plot generated during training
├── static/
│   └── index.html              # Web frontend ("Calorie Burn Engine")
├── tests/
│   └── test_app.py             # API, validation, and regression tests
├── app.py                      # FastAPI application and inference endpoints
├── train.py                    # Data preprocessing, training, and MLflow logging
├── Dockerfile                  # Production container image definition
├── requirements.txt            # Full training, tracking, and testing dependencies
├── requirements-serve.txt      # Minimal runtime dependencies for serving
└── README.md
```

---

## Dataset & Preprocessing

The training dataset (`data/Fitness.csv`) contains **1,000** workout records with the following raw columns:
`User_ID`, `Gender`, `Age`, `Height`, `Weight`, `Duration`, `Heart_Rate`, `Calories`.

During training (`train.py`):
1. **Outlier Filtering**: Drops records with `Duration > 150` minutes.
2. **Missing Value Imputation**: Fills missing `Heart_Rate` and `Age` values with their respective column medians.
3. **Feature Engineering**:
   - Discretizes `Age` into `Age_Group`: `1` (`0–25`), `2` (`26–45`), `3` (`46–65`), `4` (`66–120`).
   - Encodes `Gender` as `Male -> 1`, `Female -> 0`.
   - Drops `User_ID` and raw `Age`.
4. **Train/Test Split & Scaling**: 80/20 split (`random_state=42`) followed by `StandardScaler` normalization.

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Dev2809Verma/Calories-Burnt-Fitness-Tracker-Prediction.git
cd Calories-Burnt-Fitness-Tracker-Prediction
```

### 2. Create a Virtual Environment & Install Dependencies

```bash
python -m venv venv

# Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# macOS / Linux
source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Train the Model

Run `train.py` to preprocess the dataset, train the Random Forest model, log metrics/artifacts to MLflow, and save `model/model.joblib`:

```bash
python train.py --model_type rf --n_estimators 100 --max_depth 6
```

*(Optional)* Launch the MLflow UI to inspect runs, metrics, and plots:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 4. Run the FastAPI Server

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

- **Web UI**: [http://localhost:8000](http://localhost:8000)
- **Interactive API Docs (Swagger)**: [http://localhost:8000/docs](http://localhost:8000/docs)

### 5. Run Tests

```bash
pytest -v --tb=short
```

---

## API Reference

### `GET /health`

Checks server readiness and whether `model/model.joblib` is loaded.

**Response (`200 OK`)**
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### `POST /predict`

Predicts calories burnt and returns workout feedback tips.

**Request Body Constraints**
| Field | Type | Range / Values |
| :--- | :--- | :--- |
| `Gender` | `int` | `0` (Female) or `1` (Male) |
| `Height` | `float` | `120.0` – `220.0` (cm) |
| `Weight` | `float` | `30.0` – `200.0` (kg) |
| `Duration` | `float` | `1.0` – `150.0` (minutes) |
| `Heart_Rate` | `float` | `40.0` – `220.0` (bpm) |
| `Age_Group` | `int` | `1` (`<=25`), `2` (`26–45`), `3` (`46–65`), `4` (`>65`) |

**Example Request**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Gender": 1,
    "Height": 175.0,
    "Weight": 80.0,
    "Duration": 45.0,
    "Heart_Rate": 148.0,
    "Age_Group": 2
  }'
```

**Example Response (`200 OK`)**
```json
{
  "predicted_calories": 214.63,
  "feedback_tips": [
    "Drink 500ml of water to rehydrate.",
    "High-intensity zone detected. Great cardio effort!"
  ]
}
```

---

## Docker Deployment

Build and run the lightweight serving container (ensure `model/model.joblib` exists before building):

```bash
docker build -t calorie-burn-predictor .
docker run -p 8000:8000 calorie-burn-predictor
```

Then open [http://localhost:8000](http://localhost:8000) in your browser.

---

## CI/CD Pipeline

The GitHub Actions workflow (`.github/workflows/ci.yml`) runs on every `push` and `pull_request` to `main` or `master`:
1. Sets up Python `3.11` with `pip` caching.
2. Installs dependencies from `requirements.txt`.
3. Executes `python train.py --model_type rf --n_estimators 100 --max_depth 6` to generate the model artifact.
4. Runs `pytest -v --tb=short` to verify endpoint health, UI rendering, input validation (`422`), and domain regression logic.
