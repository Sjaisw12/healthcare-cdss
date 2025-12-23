from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.models.predict import predict_normalized, predict_raw
from src.api.schemas import PatientInputNormalized, PatientInputRaw

app = FastAPI(
    title="Clinical Decision Support System (CDSS)",
    description="Heart Disease Risk Prediction with Explainable AI",
    version="1.1"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def health_check():
    return {"status": "CDSS API is running"}

@app.post("/predict")
def predict_normalized_endpoint(patient: PatientInputNormalized):
    return predict_normalized(patient.dict())

@app.post("/predict/raw")
def predict_raw_endpoint(patient: PatientInputRaw):
    return predict_raw(patient.dict())
