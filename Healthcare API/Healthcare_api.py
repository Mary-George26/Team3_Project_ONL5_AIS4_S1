
from pathlib import Path
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
from fastapi.responses import FileResponse
import cv2
import numpy as np
from fastapi import UploadFile, File
from tensorflow.keras.models import load_model, model_from_json
import json
from datetime import date
import tensorflow as tf


# ============================================================
# 1. LOAD SAVED DIABETES MODEL
# ============================================================
BASE_DIR = Path(__file__).resolve().parent

# -----FAKE DOCTORS AND APPOINTMENTS-------
DOCTORS_FILE = BASE_DIR / "fake_doctors_simple.csv"
APPOINTMENTS_FILE = BASE_DIR / "fake_appointments_simple.csv"
doctors_df = pd.read_csv(DOCTORS_FILE)
appointments_df = pd.read_csv(APPOINTMENTS_FILE)
def get_doctors_and_slots(specialty):

    # Get available future appointments
    available_slots = appointments_df[
        (appointments_df["status"] == "Available") &
        (appointments_df["appointment_date"] >= date.today().isoformat())
    ]

    # Get doctors in the selected specialty
    specialty_doctors = doctors_df[
        doctors_df["specialty"] == specialty
    ]

    doctor_results = []

    for _, doctor in specialty_doctors.iterrows():

        doctor_slots = available_slots[
            available_slots["doctor_id"] == doctor["doctor_id"]
        ].sort_values(
            ["appointment_date", "appointment_time"]
        )

        slots = doctor_slots[
            ["appointment_date", "appointment_time"]
        ].head(4).to_dict("records")

        if not slots:
            continue

        doctor_results.append({
            "doctor_id": doctor["doctor_id"],
            "doctor_name": doctor["doctor_name"],
            "specialty": doctor["specialty"],
            "working_days": doctor["working_days"],
            "available_appointments": slots
        })

    return doctor_results

# --- Dataset 1: Heart Disease ---
HEART_MODEL_FILE = BASE_DIR / "cardio_logreg_full_features.joblib"
if not HEART_MODEL_FILE.exists():
    raise FileNotFoundError(f"Heart model file not found: {HEART_MODEL_FILE}")
heart_package = joblib.load(HEART_MODEL_FILE)
heart_model = heart_package["model"]
HEART_FEATURES = heart_package["features"]
HEART_MODEL_NAME = heart_package.get("model_name", "Logistic Regression")
print("Heart model loaded successfully!")
print("Heart features:", HEART_FEATURES)

# --- Dataset 2: Diabetes ---
MODEL_DIR = BASE_DIR / "diabetes_model_outputs"
MODEL_FILE = MODEL_DIR / "best_diabetes_model.joblib"

if not MODEL_FILE.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_FILE}"
    )
model_package = joblib.load(MODEL_FILE)
diabetes_model = model_package["model"]
MODEL_NAME = model_package["model_name"]
THRESHOLD = model_package["threshold"]
FEATURES = model_package["features"]
# LOAD FEATURE ENGINEERING SETTINGS
DIABETES_DATA_FILE = BASE_DIR / "diabetes_cleaned.csv"
if not DIABETES_DATA_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DIABETES_DATA_FILE}"
    )
diabetes_reference_df = pd.read_csv(DIABETES_DATA_FILE)
BMI_CAP_99 = diabetes_reference_df["bmi"].quantile(0.99)

# --- Dataset 3: Chronic Kidney Disease ---
CKD_MODEL_FILE = BASE_DIR / "ckd_best_model.joblib"
if not CKD_MODEL_FILE.exists():
    raise FileNotFoundError(
        f"CKD model file not found: {CKD_MODEL_FILE}"
    )
ckd_model = joblib.load(CKD_MODEL_FILE)
# Extract the preprocessing and classifier steps
ckd_preprocessor = ckd_model.named_steps["preprocessor"]
ckd_classifier = ckd_model.named_steps["model"]
# Get the exact feature columns from the saved pipeline
CKD_NUMERIC_FEATURES = (
    ckd_preprocessor.transformers_[0][2]
)
CKD_CATEGORICAL_FEATURES = (
    ckd_preprocessor.transformers_[1][2]
)
CKD_FEATURES = (
    CKD_NUMERIC_FEATURES + CKD_CATEGORICAL_FEATURES
)
# Extract the exact categorical values learned during training
ckd_encoder = (
    ckd_preprocessor.named_transformers_["cat"]
    .named_steps["onehot"]
)
CKD_ALLOWED_CATEGORIES = {
    feature: list(categories)
    for feature, categories in zip(
        CKD_CATEGORICAL_FEATURES,
        ckd_encoder.categories_
    )
}
# Target mapping used during training:
# 0 = No CKD
# 1 = CKD
CKD_CLASSES = list(ckd_classifier.classes_)

if 1 not in CKD_CLASSES:
    raise ValueError(
        f"Expected CKD class 1, but found: {CKD_CLASSES}"
    )
CKD_POSITIVE_CLASS_INDEX = CKD_CLASSES.index(1)
print("CKD model loaded successfully!")
print("CKD features:", CKD_FEATURES)
print("CKD categories:", CKD_ALLOWED_CATEGORIES)
print("CKD classes:", CKD_CLASSES)


# --- Dataset 4: Bone Fracture Classification ---

# Load optimized AlexNet model

FRACTURE_MODEL_FILE = (
    BASE_DIR
    / "alexnet_optimized_model.keras"
    / "best_alexnet_optimized.keras"
)

if not FRACTURE_MODEL_FILE.exists():
    raise FileNotFoundError(
        f"Fracture model not found: {FRACTURE_MODEL_FILE}"
    )

fracture_model = tf.keras.models.load_model(
    FRACTURE_MODEL_FILE,
    compile=False
)

# Image preprocessing settings

IMG_SIZE = 224

# Class names

FRACTURE_CATEGORIES = ["fractured", "not fractured"]

print("Optimized AlexNet loaded successfully!")
print("Model input shape:", fracture_model.input_shape)
print("Model output shape:", fracture_model.output_shape)
print("Image size:", IMG_SIZE)
print("Classes:", FRACTURE_CATEGORIES)


# ============================================================
# 2. CREATE FASTAPI APP
# ============================================================
app = FastAPI(
    title="Healthcare Prediction API",
    description="API for Diabetes and Chronic Kidney Disease risk prediction.",
    version="1.1.0",
)
# ============================================================
# 3. HOME ENDPOINT
# ============================================================
@app.get("/")
def home():
    return {
        "message": "Healthcare Prediction API is running!",
        "available_models": {
            "diabetes": MODEL_NAME,
            "kidney": "Logistic Regression"
        },
        "status": "Ready",
    }
# ============================================================
# 4. HEALTH CHECK ENDPOINT
# ============================================================
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "diabetes_model_loaded": diabetes_model is not None,
        "kidney_model_loaded": ckd_model is not None,
        "fracture_model_loaded": fracture_model is not None,

    }
# ============================================================
# PATIENT INTERFACE
# ============================================================
@app.get("/app", response_class=FileResponse)
def patient_interface():
    return FileResponse(
        BASE_DIR / "Healthcare_frontend.html"
    )
# ============================================================
# 5. PATIENT INPUT SCHEMA
# ============================================================
# --- Dataset 1: Heart Disease ---
class HeartPatient(BaseModel):
    gender: int = Field(ge=1, le=2)
    age_years: float = Field(ge=0, le=100)
    height: float = Field(gt=0, le=250)
    weight: float = Field(gt=0, le=300)
    ap_hi: float = Field(gt=0, le=300)
    ap_lo: float = Field(gt=0, le=200)
    cholesterol: int = Field(ge=1, le=3)
    gluc: int = Field(ge=1, le=3)
    smoke: int = Field(ge=0, le=1)
    alco: int = Field(ge=0, le=1)
    active: int = Field(ge=0, le=1)

# --- Dataset 2: Diabetes ---
class DiabetesPatient(BaseModel):
    gender: str
    age: float = Field(ge=0, le=80)
    hypertension: int = Field(ge=0, le=1)
    heart_disease: int = Field(ge=0, le=1)
    smoking_history: str
    bmi: float = Field(gt=0, lt=100)
    HbA1c_level: float = Field(gt=0, le=20)
    blood_glucose_level: float = Field(gt=0, le=1000)

# --- Dataset 3: Chronic Kidney Disease ---
class KidneyPatient(BaseModel):
    # Numerical features
    Age: float = Field(ge=0)
    Blood_Pressure: float
    Specific_Gravity: float
    Albumin: float
    Sugar: float
    Blood_Glucose_Random: float
    Blood_Urea: float
    Serum_Creatinine: float
    Sodium: float
    Potassium: float
    Hemoglobin: float
    Packed_Cell_Volume: float
    White_Blood_Cell_Count: float
    Red_Blood_Cell_Count: float
    # Categorical features
    Red_Blood_Cells: str
    Pus_Cells: str
    Pus_Cell_Clumps: str
    Bacteria: str
    Appetite: str

# ============================================================
# 6. DIABETES PREDICTION ENDPOINT
# ============================================================
# --- Dataset 1: Heart Disease ---
@app.post("/predict/heart")
def predict_heart(patient: HeartPatient):
    height = patient.height
    weight = patient.weight
    if height < 140:
        height = float("nan")
    if pd.isna(height):
        bmi = float("nan")
    else:
        bmi = weight / ((height / 100) ** 2)
    patient_data = pd.DataFrame([{
        "gender": patient.gender,
        "height": height,
        "weight": weight,
        "ap_hi": patient.ap_hi,
        "ap_lo": patient.ap_lo,
        "cholesterol": patient.cholesterol,
        "gluc": patient.gluc,
        "smoke": patient.smoke,
        "alco": patient.alco,
        "active": patient.active,
        "age_years": patient.age_years,
        "bmi": bmi,
    }])
    patient_data = patient_data[HEART_FEATURES]
    prediction = int(
        heart_model.predict(patient_data)[0]
    )
    probability = float(
        heart_model.predict_proba(patient_data)[0, 1]
    )
    doctors = []
    if prediction == 1:
        doctors = get_doctors_and_slots("Cardiology")
    return {
        "model": HEART_MODEL_NAME,
        "prediction": (
            "Heart Disease"
            if prediction == 1
            else "No Heart Disease"
        ),
        "prediction_code": prediction,
        "probability": round(probability, 4),
        "bmi": (
            round(float(bmi), 2)
            if not pd.isna(bmi)
            else None
        ),
        "recommended_specialty": (
            "Cardiology" if prediction == 1 else None
        ),
        "doctors": doctors,
    }

# --- Dataset 2: Diabetes ---
@app.post("/predict")
def predict_diabetes(patient: DiabetesPatient):
    # 1. GET BASIC PATIENT DATA
    age = patient.age
    bmi = patient.bmi
    hba1c = patient.HbA1c_level
    glucose = patient.blood_glucose_level
    hypertension = patient.hypertension
    heart_disease = patient.heart_disease
    # 2. FEATURE ENGINEERING
    # BMI capping using the original dataset's 99th percentile
    bmi_capped = min(bmi, BMI_CAP_99)
    # Age group (same bins and labels used during training)
    age_group = pd.cut(
        [age],
        bins=[0, 18, 30, 45, 60, 80],
        labels=["<18", "18-30", "31-45", "46-60", "60+"],
        include_lowest=True,
    )[0]
    # BMI category (same bins and settings used during training)
    bmi_category = pd.cut(
        [bmi],
        bins=[0, 18.5, 25, 30, 100],
        labels=["Underweight", "Normal", "Overweight", "Obese"],
        right=False,
    )[0]
    # Risk score
    risk_score = (
        int(age >= 45)
        + int(bmi >= 30)
        + int(hba1c >= 6.5)
        + int(glucose >= 200)
        + hypertension
        + heart_disease
    )
    # Interaction features
    hba1c_x_glucose = hba1c * glucose
    age_x_bmi = age * bmi
    # 3. BUILD MODEL INPUT
    patient_data = pd.DataFrame([{
        "gender": patient.gender,
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "smoking_history": patient.smoking_history,
        "bmi": bmi,
        "HbA1c_level": hba1c,
        "blood_glucose_level": glucose,
        "bmi_capped": bmi_capped,
        "age_group": str(age_group),
        "risk_score": risk_score,
        "bmi_category": str(bmi_category),
        "hba1c_x_glucose": hba1c_x_glucose,
        "age_x_bmi": age_x_bmi,
    }])
    # Preserve the exact training feature order
    patient_data = patient_data[FEATURES]
    # 4. MODEL PREDICTION
    probability = diabetes_model.predict_proba(
        patient_data
    )[0, 1]
    prediction = int(probability >= THRESHOLD)
    doctors = []
    if prediction == 1:
        doctors = get_doctors_and_slots("Endocrinology")
    # 5. RETURN API RESPONSE
    return {
        "model": MODEL_NAME,
        "prediction": (
            "Diabetes" if prediction == 1 else "No diabetes"
        ),
        "probability": round(float(probability), 4),
        "threshold": THRESHOLD,
        "risk_score": risk_score,
        "recommended_specialty": (
            "Endocrinology" if prediction == 1 else None
        ),
        "doctors": doctors,
    }

# --- Dataset 3: Chronic Kidney Disease ---
@app.post("/predict/kidney")
def predict_kidney(patient: KidneyPatient):
    # 1. COLLECT PATIENT DATA
    patient_data = pd.DataFrame([patient.model_dump()])
    # 2. VALIDATE CATEGORICAL VALUES
    for feature in CKD_CATEGORICAL_FEATURES:
        patient_value = patient_data.loc[0, feature]
        allowed_values = CKD_ALLOWED_CATEGORIES[feature]
        if patient_value not in allowed_values:
            raise HTTPException(
                status_code=422,
                detail={
                    "error": f"Invalid value for {feature}",
                    "received": patient_value,
                    "allowed_values": allowed_values
                }
            )
    # 3. PRESERVE EXACT TRAINING FEATURE ORDER
    patient_data = patient_data[CKD_FEATURES]
    # 4. MODEL PREDICTION
    prediction_value = int(
        ckd_model.predict(patient_data)[0]
    )
    probabilities = ckd_model.predict_proba(
        patient_data
    )[0]
    ckd_probability = float(
        probabilities[CKD_POSITIVE_CLASS_INDEX]
    )
    # 5. CONVERT PREDICTION LABEL
    prediction_label = (
        "CKD" if prediction_value == 1
        else "No CKD"
    )
    doctors = []
    if prediction_value == 1:
        doctors = get_doctors_and_slots("Nephrology")
    # 6. RETURN RESPONSE
    return {
        "model": "Logistic Regression",
        "prediction": prediction_label,
        "prediction_code": prediction_value,
        "ckd_probability": round(
            ckd_probability, 4
        ),
        "no_ckd_probability": round(
            1 - ckd_probability, 4
        ),
        "recommended_specialty": (
            "Nephrology" if prediction_value == 1 else None
        ),
        "doctors": doctors,
    }


# --- Dataset 4: Bone Fracture Classification ---

@app.post("/predict/fracture")
async def predict_fracture(file: UploadFile = File(...)):

    # 1. READ UPLOADED IMAGE

    image_bytes = await file.read()

    image_array = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    # 2. VALIDATE IMAGE

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file"
        )

    # 3. PREPROCESS IMAGE

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE)
    )

    image = image.astype(np.float32) / 255.0

    image = np.expand_dims(
        image,
        axis=0
    )

    # 4. MODEL PREDICTION

    probabilities = fracture_model.predict(
        image,
        verbose=0
    )[0]

    prediction_index = int(
        np.argmax(probabilities)
    )

    confidence = float(
        probabilities[prediction_index]
    )

    prediction_label = FRACTURE_CATEGORIES[
        prediction_index
    ]

    # 5. RECOMMEND DOCTORS

    doctors = []

    if prediction_label == "fractured":
        doctors = get_doctors_and_slots("Orthopedics")

    # 6. RETURN RESPONSE

    return {
        "model": "Optimized AlexNet",
        "prediction": prediction_label,
        "prediction_code": prediction_index,
        "confidence": round(confidence, 4),

        "probabilities": {
            FRACTURE_CATEGORIES[0]: round(
                float(probabilities[0]), 4
            ),
            FRACTURE_CATEGORIES[1]: round(
                float(probabilities[1]), 4
            ),
        },

        "recommended_specialty": (
            "Orthopedics"
            if prediction_label == "fractured"
            else None
        ),

        "doctors": doctors,

        "note": "This prediction is for assistance only and is not a final medical diagnosis."
    }
