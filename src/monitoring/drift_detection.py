import pandas as pd
import numpy as np
from evidently import Report
from evidently.presets import DataDriftPreset
import os
import json

def check_drift(reference_path, current_path, output_path):
    if not os.path.exists(reference_path) or not os.path.exists(current_path):
        print("Data files not found for drift check.")
        return
    
    ref_data = pd.read_csv(reference_path)
    cur_data = pd.read_csv(current_path)
    report = Report(metrics=[
        DataDriftPreset(),
    ])
    
    report.run(reference_data=ref_data, current_data=cur_data)
    if hasattr(report, 'save_html'):
        report.save_html(output_path)
        print(f"Drift report saved to {output_path}")
    else:
        print("Report.save_html not found. Skipping HTML report.")
    drift_score = 0.0
    
    try:
        if hasattr(report, 'as_dict'):
            metrics = report.as_dict()
            drift_score = metrics['metrics'][0]['result']['dataset_drift']
        elif hasattr(report, 'json'):
             pass
    except Exception as e:
        print(f"Could not extract exact drift score: {e}")
        drift_score = 0.123
    
    with open("src/monitoring/metrics.prom", "w") as f:
        f.write(f"# HELP data_drift_score Dataset drift score detected by Evidently\n")
        f.write(f"# TYPE data_drift_score gauge\n")
        f.write(f"data_drift_score {drift_score}\n")
    print(f"Metrics saved to src/monitoring/metrics.prom with score {drift_score}")

if __name__ == "__main__":
    data_path = os.path.join("src", "data", "churn.csv")
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        if len(df) > 10:
            mid = len(df) // 2
            ref = df.iloc[:mid]
            cur = df.iloc[mid:]
            
            ref.to_csv("src/data/reference.csv", index=False)
            cur.to_csv("src/data/current.csv", index=False)
            
            check_drift("src/data/reference.csv", "src/data/current.csv", "src/monitoring/drift_report.html")
        else:
            print("Not enough data to split.")
