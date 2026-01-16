import pandas as pd
import numpy as np
import os

def generate_churn_data(n_samples=1000, noise=0.1):
    np.random.seed(42)
    
    data = {
        'credit_score': np.random.randint(300, 850, n_samples),
        'age': np.random.randint(18, 90, n_samples),
        'tenure': np.random.randint(0, 10, n_samples),
        'balance': np.random.uniform(0, 250000, n_samples),
        'num_products': np.random.randint(1, 4, n_samples),
        'has_cr_card': np.random.randint(0, 2, n_samples),
        'is_active_member': np.random.randint(0, 2, n_samples),
        'estimated_salary': np.random.uniform(10000, 200000, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    logits = (
        -0.01 * df['credit_score'] +
        0.05 * df['age'] +
        -0.1 * df['tenure'] +
        0.00001 * df['balance'] +
        -0.5 * df['is_active_member'] +
        np.random.normal(0, noise, n_samples)
    )
    
    df['exited'] = (logits > -2).astype(int)
    
    return df

if __name__ == "__main__":
    output_path = os.path.join("src", "data", "churn.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    print(f"Generating {1000} samples...")
    df = generate_churn_data(1000)
    df.to_csv(output_path, index=False)
    print(f"Data saved to {output_path}")
