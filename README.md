# End-to-End MLOps Pipeline for Churn Prediction

This project demonstrates a fully automated MLOps pipeline for churn prediction using Python, Scikit-learn/XGBoost, BentoML, MLflow, and Prefect.

## Structure
- `src/data`: Data generation scripts.
- `src/models`: Model training with MLflow tracking.
- `src/serving`: BentoML service definition.
- `src/pipeline`: Prefect orchestration flow.
- `src/monitoring`: Drift detection with Evidently.

## Requirements
Install dependencies:
```bash
pip install -r requirements.txt
```

## Running the Pipeline
Run the full pipeline (Generate Data -> Train -> Monitor):
```bash
python src/pipeline/flow.py
```

## Serving the Model
Serve the model locally:
```bash
bentoml serve src.serving.service:svc
```

## Automatic Verification
Run the autocheck script to verify the entire pipeline and API:
```bash
python autocheck.py
```
