import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score
import mlflow
import mlflow.xgboost
import bentoml
import os

def train():
    data_path = os.path.join("src", "data", "churn.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"{data_path} not found. Run generate_data.py first.")
    
    df = pd.read_csv(data_path)
    X = df.drop("exited", axis=1)
    y = df["exited"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    mlflow.set_experiment("churn_prediction")
    mlflow.xgboost.autolog()
    
    with mlflow.start_run():
        model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
        model.fit(X_train, y_train)
        
        preds = model.predict(X_test)
        accuracy = accuracy_score(y_test, preds)
        precision = precision_score(y_test, preds)
        recall = recall_score(y_test, preds)
        
        print(f"Accuracy: {accuracy}")
        print(f"Precision: {precision}")
        print(f"Recall: {recall}")
        
        mlflow.log_metrics({
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall
        })
        
        bento_model = bentoml.xgboost.save_model("churn_model", model)
        print(f"Model saved to BentoML: {bento_model.tag}")

if __name__ == "__main__":
    train()
