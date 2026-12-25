import pandas as pd
import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI()

loaded_scaler = joblib.load("artifacts/scaler.joblib") 
loaded_random_forest = joblib.load("artifacts/random_forest.joblib")

class Transaction(BaseModel):
    Time: float
    Features: list[float] = Field(min_length=28, max_length=28)
    Amount: float

@app.post("/predict")
def prediction(transac: Transaction):
    dataset: list[float] = [transac.Time] + transac.Features + [transac.Amount]
    df = pd.DataFrame(data=[dataset], columns=["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"], dtype=float)
    transaction_scaler = loaded_scaler.transform(df)
    predicted_transaction = loaded_random_forest.predict(transaction_scaler)
    prediction = int(predicted_transaction[0])
    if(prediction == 0):
        return {
            "prediction": prediction,
            "message": "the transaction is normal"
        }
    return {
        "prediction": prediction,
        "message": "suspected fraud"}
    
@app.get("/health")
def main():
    return {"message": "ok"}
