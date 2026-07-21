from pydantic import BaseModel

class PredictionRequest(BaseModel):
    inputs: float

class PredictionResponse(BaseModel):
    score: float