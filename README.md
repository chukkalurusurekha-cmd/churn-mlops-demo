# Churn MLOps Demo

A small end-to-end project that shows the core MLOps loop in about 30 minutes:

**Data -> Train + track (MLflow) -> Serve (FastAPI) -> Package (Docker) -> Test (pytest + CI) -> Monitor (drift check)**

The model predicts whether a telecom customer will churn. It uses synthetic data, so there is nothing to download.
The model is deliberately simple. The point is the system around it.

```
churn-mlops-demo/
├── src/
│   ├── generate_data.py   # creates synthetic train + new + drifted data
│   ├── train.py           # trains 3 models, logs to MLflow, saves best
│   ├── app.py             # FastAPI service (/health, /predict)
│   └── drift_check.py     # compares new data with training data
├── tests/                 # pytest tests for API and drift
├── Dockerfile             # packages the API
├── .github/workflows/ci.yml   # runs tests on every push
└── requirements.txt
```

## Setup (once)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Demo script (follow in order)

### Step 1: Create data
```bash
python -m src.generate_data
```
Creates `data/train.csv`, `data/new_data_normal.csv` and `data/new_data_drifted.csv`.

### Step 2: Train and track with MLflow
```bash
python -m src.train
mlflow ui
```
Open http://127.0.0.1:5000 and select the **churn-demo** experiment.
Show the 3 runs, compare their AUC and F1 values, and point out the logged parameters.
The best model is saved to `models/model.joblib`.

> Talking point: "Which run gave the best model and with what settings?" Answered in one click.

### Step 3: Serve the model with FastAPI
```bash
uvicorn src.app:app --reload
```
Open http://127.0.0.1:8000/docs and try `/predict` with:
```json
{"tenure": 3, "monthly_charges": 95.5, "support_calls": 5, "contract_months": 1}
```
Then try a loyal customer: `{"tenure": 60, "monthly_charges": 40, "support_calls": 0, "contract_months": 24}`.
Then send a bad value (`"tenure": -5`) and show the validation error (422).

Or use curl:
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"tenure":3,"monthly_charges":95.5,"support_calls":5,"contract_months":1}'
```

### Step 4: Run tests
```bash
pytest -v
```
Show the 9 passing tests. Then break something on purpose (for example, change the `risk` thresholds in `app.py` or change `ge=0` to `ge=5`) and show the failing test.

### Step 5: Package with Docker
```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```
Open http://127.0.0.1:8000/docs again. It works the same, now inside a container.

> Talking point: "Works on my machine" is no longer a problem.

### Step 6: CI pipeline
Push the project to GitHub. The workflow in `.github/workflows/ci.yml` trains the model and runs the tests automatically on every push or pull request.
Open a pull request with a failing test and show the red cross.

### Step 7: Monitor for drift
```bash
python -m src.drift_check data/new_data_normal.csv     # no drift
python -m src.drift_check data/new_data_drifted.csv    # drift detected
```
The drifted file has higher monthly charges and more support calls than the training data, so the check flags those two features and recommends retraining.

> Talking point: models degrade silently when the real world changes. Monitoring is how we find out.

## Hands-on tasks for the team (after the demo)

| Level | Task |
|-------|------|
| Easy | Add a new field `internet_service` (0/1) to the data, model and API. |
| Easy | Add a `/model-info` endpoint that returns `models/model_info.json`. |
| Medium | Add a GradientBoosting model to `train.py` and compare it in MLflow. |
| Medium | Log every prediction (input + output) to a CSV file from the API. |
| Medium | Add `black` and `flake8` to the CI workflow. |
| Hard | Register the best model in the MLflow Model Registry and load it in the API from there. |
| Hard | Write an Airflow DAG: generate data -> train -> drift check. |
| Hard | Deploy the Docker image to your cloud and share the live URL. |
| Hard | Replace `drift_check.py` with an Evidently AI report. |

## Troubleshooting

- `ModuleNotFoundError: No module named 'src'`: run commands from the project root, using `python -m src.train` (not `python src/train.py`).
- `Model not found` (503) from the API: run `python -m src.train` first.
- Docker build fails on `COPY models/model.joblib`: train the model first, because the image copies the trained model.
- Port 8000 already in use: stop the other process or use `uvicorn src.app:app --port 8001`.
