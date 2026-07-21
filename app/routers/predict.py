from fastapi import APIRouter

from app.schemas.prediction import (
    PredictionRequest,
    PredictionResponse
)

from app.services.predictor import predict

router = APIRouter()
@router.post(
    "/predict",
    response_model= PredictionResponse
)

def predict_api(request: PredictionRequest):
    r = predict(request.inputs)

    return PredictionResponse(**r)