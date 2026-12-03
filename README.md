# Healthcare Predictive Analytics System

An end-to-end healthcare decision-support and predictive analytics system covering:
- Cardiovascular Disease risk prediction
- Chronic Kidney Disease (CKD) risk prediction
- Diabetes risk prediction
- Bone Fracture detection from X-ray images

> **Disclaimer:** This project is developed for educational and decision-support purposes only and does not replace professional medical diagnosis.

## Project Structure
- `Cardiovascular Disease dataset/` — Data processing, modeling, and evaluation files.
- `Chronic Kidney Disease/` — Data processing, modeling, and evaluation files.
- `Diabetes prediction dataset/` — Data processing, modeling, and evaluation files.
- `Bone Fracture X-Ray dataset/` — X-ray model training and evaluation files.
- `Healthcare API/` — FastAPI backend (`Healthcare_api.py`), frontend (`Healthcare_frontend.html`), models (`fracture_cnn_model.keras`, `cardio_logreg_full_features.joblib`, `ckd_best_model.joblib`, `diabetes_model_outputs/`), and runtime data (`diabetes_cleaned.csv`, `fake_doctors_simple.csv`, `fake_appointments_simple.csv`).
- `Healthcare Dashboard/` — Interactive Dash app (`dashboard.py`) with required models and cleaned datasets (`cardio_cleaned.csv`, `ckd_test_predictions.csv`, `diabetes_cleaned.csv`, `kidney_cleaned.csv`, `diabetes_model_outputs/`).

## Setup & Installation
1. Create and activate a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt

## How to Run
1. Start the **FastAPI** server from the `Healthcare API` folder:
   ```bash
   cd "Healthcare API"
   uvicorn Healthcare_api:app --reload
   ```
2. In another terminal, start the **Dash** dashboard from the `Healthcare Dashboard` folder:
   ```bash
   cd "Healthcare Dashboard"
   python dashboard.py
   ```
