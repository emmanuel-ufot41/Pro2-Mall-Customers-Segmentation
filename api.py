import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
from segment import INC, SPEND, assign, load

app = FastAPI(title="Customer Segmentation API")
m = load()

class Customer(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    age: int = Field(ge=18, le=100)
    annual_income_k: float = Field(ge=0)
    spending_score: float = Field(ge=1, le=100)

@app.post("/segment")
def segment(customers: list[Customer]):
    df = pd.DataFrame([{"Age": c.age, INC: c.annual_income_k, SPEND: c.spending_score} for c in customers],
                      columns=["Age", INC, SPEND])
    r = assign(df, m)
    return [{"cluster": int(c), "segment": s} for c, s in zip(r.Cluster, r.Segment)]
