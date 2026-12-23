"""FastAPI model service. Run: uvicorn api:app --port 8000 (from the ml/ folder)."""
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from predict import predict, InvalidInput, load_model
from config import FEATURES

@asynccontextmanager
async def lifespan(_app):
    load_model()
    yield


app = FastAPI(title="Student Burnout Predictor", version="2.0", lifespan=lifespan)


class Features(BaseModel):
    study_hours: float
    sleep_hours: float
    breaks: float
    stress_level: float
    exercise_hours: float
    deadlines_week: float


@app.get("/health")
def health():
    return {"status": "ok", "features": FEATURES}


@app.post("/predict")
def predict_route(body: Features):
    try:
        return predict(body.model_dump())
    except InvalidInput as e:
        raise HTTPException(status_code=422, detail=str(e))
