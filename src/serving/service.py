import bentoml
from pydantic import BaseModel
import numpy as np
import xgboost as xgb

class ChurnInput(BaseModel):
    credit_score: int
    age: int
    tenure: int
    balance: float
    num_products: int
    has_cr_card: int
    is_active_member: int
    estimated_salary: float

@bentoml.service(name="churn_prediction_service")
class ChurnService:
    def __init__(self):
        self.model = bentoml.xgboost.load_model("churn_model:latest")

    @bentoml.api
    def predict(self, input_data: ChurnInput) -> dict:
        input_vector = np.array([[
            input_data.credit_score,
            input_data.age,
            input_data.tenure,
            input_data.balance,
            input_data.num_products,
            input_data.has_cr_card,
            input_data.is_active_member,
            input_data.estimated_salary
        ]])
        result = self.model.predict(input_vector)
        return {
            "churn_prediction": int(result[0])
        }
