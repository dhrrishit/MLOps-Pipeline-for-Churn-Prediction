import subprocess
import sys
import time
import requests
import os
import signal

def install_requirements():
    print("Installing requirements...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

def run_pipeline():
    print("Running MLOps Pipeline...")
    result = subprocess.run([sys.executable, "src/pipeline/flow.py"], capture_output=True, text=True)
    if result.returncode != 0:
        print("Pipeline failed!")
        print(result.stdout)
        print(result.stderr)
        sys.exit(1)
    print("Pipeline finished successfully.")

def test_serving():
    print("Starting BentoML Server...")
    server_process = subprocess.Popen(
        [sys.executable, "-m", "bentoml", "serve", "src.serving.service:ChurnService", "--port", "3000"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    
    try:
        print("Waiting for server to be ready...")
        max_retries = 20
        ready = False
        for i in range(max_retries):
            try:
                response = requests.get("http://localhost:3000/healthz", timeout=5)
                if response.status_code == 200:
                    ready = True
                    break
            except (requests.exceptions.ConnectionError, requests.exceptions.ReadTimeout, requests.exceptions.Timeout):
                pass
            time.sleep(2)
            print(f"Waiting... ({i+1}/{max_retries})")
        
        if not ready:
            print("Server failed to start.")
            stdout, stderr = server_process.communicate()
            print("Server Output:", stdout.decode())
            print("Server Error:", stderr.decode())
            sys.exit(1)
        
        print("Server is ready. Sending prediction request...")
        
        payload = {
            "credit_score": 600,
            "age": 40,
            "tenure": 3,
            "balance": 60000.0,
            "num_products": 2,
            "has_cr_card": 1,
            "is_active_member": 1,
            "estimated_salary": 50000.0
        }
        
        response = requests.post(
            "http://localhost:3000/predict",
            headers={"Content-Type": "application/json"},
            json={"input_data": payload}
        )
        
        if response.status_code == 200:
            print("Prediction success!")
            print("Response:", response.json())
        else:
            print(f"Prediction failed with status {response.status_code}")
            print(response.text)
            sys.exit(1)
            
    finally:
        print("Stopping server...")
        server_process.terminate()

if __name__ == "__main__":
    if not os.path.exists("requirements.txt"):
        print("requirements.txt not found!")
        sys.exit(1)
    run_pipeline()
    test_serving()
    print("\n✅ Autocheck Complete: Pipeline and Serving Verified Successfully.")
