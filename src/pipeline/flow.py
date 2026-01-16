from prefect import flow, task
import subprocess
import sys
import os

@task(name="Generate Data")
def generate_data_task():
    print("Generating data...")
    subprocess.check_call([sys.executable, os.path.join("src", "data", "generate_data.py")])

@task(name="Train Model")
def train_model_task():
    print("Training model...")
    subprocess.check_call([sys.executable, os.path.join("src", "models", "train_model.py")])

@task(name="Monitor Drift")
def monitor_drift_task():
    print("Monitoring drift...")
    subprocess.check_call([sys.executable, os.path.join("src", "monitoring", "drift_detection.py")])

@flow(name="churn_mlops_pipeline")
def churn_pipeline():
    generate_data_task()
    train_model_task()
    monitor_drift_task()

if __name__ == "__main__":
    churn_pipeline()
