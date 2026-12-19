# Healthcare Predictive Analytics System

## Overview & Team
- **Project:** Healthcare Predictive Analytics System
- **Program:** Digital Egypt Pioneers Initiative (DEPI) — Data Science Track
- **Group / Team:** `ONL5_AIS4_S1` | Team ID: `221`
- **Team Members:** Mary George Nagibe Abdelmessih, Madona Hany Shaker, Omar Abdelatty Hassan Ahmed, Aliaa Naser Abdelhamed, Mohamed Alzaeem Ghonime

This project provides an end-to-end decision-support platform covering four healthcare conditions:
- **Cardiovascular Disease** (tabular classification)
- **Chronic Kidney Disease (CKD)** (tabular classification)
- **Diabetes** (tabular classification)
- **Bone Fracture Detection** (X-ray image classification)

> **Disclaimer:** This system is intended for educational and decision-support purposes only and does not replace professional medical diagnosis or clinical validation.

---

## Module 1: Cardiovascular Disease Prediction

### Dataset Source & Description
- **Source:** Kaggle Cardiovascular Disease Dataset (`70,000` initial records, `13` columns; demographic, medical, and lifestyle features).
- **Target Variable:** `cardio` (binary classification: `0` = No cardiovascular disease, `1` = Cardiovascular disease present).

### Data Understanding, Cleaning & Preprocessing
- Dropped the identifier column (`id`) and converted `age` from days into `age_years`.
- Handled missing `height` and `weight` values using gender-based median imputation, then recalculated `BMI`.
- Removed duplicate patient records (excluding `id`) and checked for invalid/extreme measurements (`ap_hi`, `ap_lo`, `height`, `weight`).
- Used the IQR method to flag outliers while retaining plausible medical values; capped diastolic blood pressure (`ap_lo`) above `120 mmHg` at `120` while keeping original values in a reference column.
- Applied preprocessing (median imputation and standardization for Logistic Regression) inside a `Pipeline` to prevent data leakage.

### Key EDA & Dashboard Insights
- **Class Balance:** Balanced target distribution (~50.5% without disease vs. ~49.5% with disease; majority-class baseline is ~50.5%).
- **Key Risk Drivers:** Systolic and diastolic blood pressure (`ap_hi`, `ap_lo`) separate classes best; `cholesterol` (up to ~76% at level 3) and `age_years` (rising from ~17.3% under 40 to ~75.3% at 60–69) strongly correlate with disease. `height`, `gender`, `smoke`, and `alco` have weak separation.
- **Dashboard Views:** Class distribution, within-class histograms, boxplots by class, disease rate by category/age group, stacked cholesterol chart, and Age vs. Systolic BP scatter plot.

### Modeling & Evaluation
- **Validation:** Stratified 80/20 train-test split (`random_state=42`), 5-fold cross-validation for Logistic Regression (mean CV accuracy `86.98%`, best `C=0.01` with CV accuracy `86.99%`), and 3-fold `GridSearchCV` for Random Forest (`max_depth=12`, `min_samples_leaf=20`, CV accuracy `86.5%`).
- **Test Set Comparison:**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (baseline) | `0.8606` | `0.8796` | `0.8470` | `0.8630` | `0.9362` |
| Logistic Regression (tuned) | `0.8702` | `0.8894` | `0.8565` | `0.8726` | `0.9461` |
| Decision Tree (no tuning) | `0.8015` | `0.8052` | `0.8147` | `0.8099` | `0.8010` |
| Random Forest (default) | `0.8605` | `0.8745` | `0.8537` | `0.8640` | `0.9376` |
| Random Forest (tuned) | `0.8649` | `0.8863` | `0.8486` | `0.8671` | `0.9419` |

- **Selected Model:** **Logistic Regression (tuned, `C=0.01`)** was chosen for deployment due to strong generalization, regularization against overfitting, and interpretability (`ap_hi`, `age_years`, `cholesterol`, and `bmi` as leading drivers).
  - **Final Test Metrics:** Accuracy `87.02%`, Precision `88.94%`, Recall `85.65%`, F1 `87.26%`, ROC-AUC `0.9461`.
  - **Evaluation Figures:** Confusion Matrix (`TN=5,847`, `TP=6,105`, `FP=759`, `FN=1,023`), ROC Curve, and Precision-Recall Curve (`AP = 0.954`).

### API & Prediction
- **Inputs:** Gender, age, height, weight, blood pressure (`ap_hi`, `ap_lo`), cholesterol, glucose, smoking, alcohol consumption, and physical activity.
- **Automatic Features:** `BMI` calculated from height and weight.
- **Outputs:** Predicted class (`Heart Disease` or `No Heart Disease`), probability, calculated `BMI`, and Cardiology doctor/appointment recommendations.

---

## Module 2: Chronic Kidney Disease (CKD) Prediction

### Dataset & Preprocessing
- **Source:** Kaggle Chronic Kidney Disease Dataset (15,049 records; binary target `Chronic_Kidney_Disease`: `no` ~51.14% / 7,696 records vs. `si` ~48.86% / 7,353 records).
- **Cleaning & Feature Engineering:**
  - Standardized column names from Spanish to English, dropped missing target rows, and excluded `Patient_ID` as well as derived category columns (`Age_Group`, `Blood_Pressure_Category`, `Blood_Glucose_Category`) during modeling.
  - Applied mode imputation for categorical features (`Pus_Cell_Clumps`, `Bacteria`, `Appetite`) and median imputation for `Serum_Creatinine`.
  - Adjusted `Specific_Gravity` values (`>= 1000` divided by `1000` and clipped to `1.005–1.030`) and scaled/aligned `Albumin` and `Sugar` values to `0–5`, while retaining outliers flagged by IQR for inspection rather than automatic removal.
  - Built preprocessing inside a `Pipeline` and `ColumnTransformer` (median + `StandardScaler` for numeric features; most-frequent + `OneHotEncoder(handle_unknown='ignore')` for categorical features).

### Key EDA & Dashboard Insights
- **Balanced Classes:** Nearly balanced target classes (~51.1% No CKD vs. ~48.9% CKD).
- **Clinical Patterns & Sensitivity:** Explored distributions and correlations across age, blood pressure, serum creatinine, blood urea, hemoglobin, albumin, and blood glucose. A sensitivity check excluding `Red_Blood_Cells` and `Pus_Cells` showed a notable drop in performance (accuracy `92.46%`, F1 `92.33%`, ROC-AUC `96.34%`), highlighting their strong association with the target and the need to verify feature definitions and provenance.

### Modeling & Evaluation
- **Split & Validation:** 80/20 stratified train-test split (`random_state=42`, 12,039 train / 3,010 test) with 3-fold `StratifiedKFold` cross-validation on the training set (selected by mean F1-score).
- **3-Fold CV Comparison (Mean F1-Score):**
  - **Logistic Regression (`max_iter=2000`, `class_weight='balanced'`):** `99.7792%` (SD `0.02382` percentage points)
  - **Random Forest (`250` trees, `class_weight='balanced_subsample'`):** `99.7366%` (SD `0.03142` percentage points)
  - **Extra Trees (`250` trees, `class_weight='balanced'`):** `99.7366%` (SD `0.03142` percentage points)
- **Final Test Set Performance (Logistic Regression):** Accuracy `99.83%`, Precision `99.80%`, Recall `99.86%`, F1-score `99.83%`, ROC-AUC `99.96%` (confusion matrix: `[[1536, 3], [2, 1469]]`). Note that such high metrics on this dataset warrant external validation and review of feature provenance before any real-world application.

### API & Inference
- Served via `/predict/kidney` in FastAPI using 19 clinical/lab inputs, returning CKD/No CKD prediction and probabilities, along with **Nephrology** specialty recommendations and available appointment slots.

---

## Module 3: Diabetes Prediction

### Dataset & Preprocessing
- **Source:** Kaggle Diabetes Dataset (`diabetes_cleaned.csv` — 95,968 final records, 15 columns, 0 missing values; class distribution: ~91.16% non-diabetic / 87,487 rows vs. ~8.84% diabetic / 8,481 rows).
- **Cleaning & Feature Engineering:**
  - Started from 100,000 rows and 9 columns, removed 3,854 full duplicates and 178 extra duplicates after label standardization, and standardized `gender` and `smoking_history` (mapping `No Info` to `unknown` and merging `not current` and `ever` into `former`).
  - Engineered derived features including `bmi_capped` (99th percentile), `age_group`, `bmi_category`, `risk_score`, `hba1c_x_glucose`, and `age_x_bmi`, using `ColumnTransformer` with `StandardScaler` and `OneHotEncoder(handle_unknown='ignore')`.

### Key EDA & Dashboard Insights
- **Imbalanced Classes & Top Drivers:** Diabetic cases represent ~8.84% of the dataset, with markedly higher mean blood glucose (194.02 vs. 132.81) and HbA1c (6.93 vs. 5.40), and the strongest linear correlation coming from `hba1c_x_glucose` (`0.570`).
- **Demographic & Risk Trends:** Prevalence increases across older ages (~20.9% in `60+`), higher BMI/obesity (~18.0%), and higher `risk_score`.
- **Dashboard Views:** Covers patient exploration (filters, KPIs, lab scatter plots, group rates), model evaluation (threshold controls, ROC curve, top standardized drivers), and individual patient risk estimation.

### Modeling & Evaluation
- **Comparison at Threshold `0.35` (Stratified 80/20 Split):**
  - **Gradient Boosting:** Accuracy `97.16%`, Precision `90.33%`, Recall `75.37%`, F1-Score `0.8218`, ROC-AUC `0.9807`
  - **Random Forest:** Accuracy `96.61%`, Precision `83.76%`, Recall `75.58%`, F1-Score `0.7946`, ROC-AUC `0.9720`
  - **Logistic Regression:** Accuracy `84.34%`, Precision `35.23%`, Recall `95.97%`, F1-Score `0.5154`, ROC-AUC `0.9725`
- **Selected Model:** **Gradient Boosting** (`best_diabetes_model.pkl`) was selected for offering the best balance between precision (`90.33%`) and recall (`75.37%`) with the highest F1-score (`0.8218`) and ROC-AUC (`0.9807`).

### API & Inference
- Served via `/predict` in FastAPI using patient demographic, medical history, BMI, HbA1c, and blood glucose inputs, computing the engineered features automatically, returning the prediction, probability, decision threshold, and risk score, and suggesting **Endocrinology** consultations and appointments.

---

## Module 4: Bone Fracture Detection Using X-Ray Images

### Dataset Source and Description
The dataset used in this module is the **Bone Fracture Multi-Region X-Ray Data**, obtained from Kaggle. It contains **10,581** X-ray images across multiple body regions, classified into two categories:
- **Fractured:** Images showing bone fractures.
- **Not Fractured:** Images showing no bone fractures.

### Data Preparation and Preprocessing
- **Group-Aware Data Splitting:** Images were grouped before splitting to prevent data leakage across the training, validation, and testing sets.
- **Image Validation:** Loaded images using OpenCV (`cv2.imread`) while skipping corrupted or unreadable files.
- **Image Resizing:** Standardized all images to **60 × 60** pixels.
- **Duplicate Removal:** Identified and removed duplicate images during data preparation.

### Processed Dataset Distribution

| Dataset Split | Fractured | Not Fractured | Total |
| :--- | :---: | :---: | :---: |
| **Training** | 4,606 | 4,640 | 9,246 |
| **Validation** | 337 | 492 | 829 |
| **Testing** | 238 | 268 | 506 |
| **Total** | **5,181** | **5,400** | **10,581** |

### Model Development
A **Convolutional Neural Network (CNN)** was built and trained from scratch for binary classification. The architecture consists of three convolutional layers, MaxPooling layers, and fully connected layers, trained for **10 epochs** with validation monitoring.

### Model Evaluation
The model was evaluated on the test set using **Accuracy**, **Precision**, **Recall**, **F1-Score**, and **ROC-AUC**.

#### Test Set Performance
- **Accuracy:** `98.81%`
- **ROC-AUC:** `0.9935`
- **F1-Score:** `0.99`

#### Class-Wise Performance

| Class | Precision | Recall |
| :--- | :---: | :---: |
| **Fractured** | 0.98 | 1.00 |
| **Not Fractured** | 1.00 | 0.98 |

### API Integration and Prediction
The trained CNN model is integrated into the application using **FastAPI**. The endpoint accepts uploaded X-ray images, applies the required preprocessing pipeline, and returns the predicted class (**Fractured** or **Not Fractured**) along with a confidence score. When a fracture is detected, the system recommends **Orthopedics** specialists and available appointment slots.

> **Disclaimer:** This module supports preliminary fracture screening only and does not replace professional medical diagnosis.
---

## System Integration, Limitations & Future Work
- **End-to-End Workflow:** Integrates Cardiovascular Disease, CKD, Diabetes, and Bone Fracture models with FastAPI endpoints, Dash/patient interfaces, specialty recommendations (`Cardiology`, `Nephrology`, `Endocrinology`, `Orthopedics`), and appointment scheduling views.
- **Limitations:** Trained on public datasets without clinical validation or real-time hospital EHR/booking integration; intended strictly for educational and preliminary decision support rather than medical diagnosis.
- **Future Improvements:** Validate on broader clinical cohorts, integrate hospital systems with proper authorization and real-time scheduling, and expand interface and diagnostic coverage.

---

## Project Structure
- `Cardiovascular Disease dataset/` — Data processing, modeling, and evaluation files.
- `Chronic Kidney Disease/` — Data processing, modeling, and evaluation files.
- `Diabetes prediction dataset/` — Data processing, modeling, and evaluation files.
- `Bone Fracture X-Ray dataset/` — X-ray model training and evaluation files.
- `Healthcare API/` — FastAPI backend (`Healthcare_api.py`), frontend (`Healthcare_frontend.html`), models (`fracture_cnn_model.keras`, `cardio_logreg_full_features.joblib`, `ckd_best_model.joblib`, `diabetes_model_outputs/`), and runtime data (`diabetes_cleaned.csv`, `fake_doctors_simple.csv`, `fake_appointments_simple.csv`).
- `Healthcare Dashboard/` — Interactive Dash app (`dashboard.py`) with required models and cleaned datasets (`cardio_cleaned.csv`, `ckd_test_predictions.csv`, `diabetes_cleaned.csv`, `kidney_cleaned.csv`, `diabetes_model_outputs/`).
- `healthcare-predictive-analytics-system/` — Unified application workspace combining the FastAPI backend (`Healthcare_api.py`), prediction frontend (`Healthcare_frontend.html`), interactive Dash dashboard (`dashboard.py`), unified server entry point (`unified_app.py`), trained models (`fracture_cnn_model.keras`, `cardio_logreg_full_features.joblib`, `ckd_best_model.joblib`, `diabetes_model_outputs/`), and cleaned datasets (`cardio_cleaned.csv`, `ckd_test_predictions.csv`, `diabetes_cleaned.csv`, `kidney_cleaned.csv`, `fake_doctors_simple.csv`, `fake_appointments_simple.csv`).

## Setup & Installation
1. Create and activate a virtual environment.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

## How to Run

### 1. Run the Unified Application (Recommended)
Start the integrated FastAPI + Dash server (which serves the prediction APIs, the analytics dashboard, and the embedded patient prediction interface):

cd healthcare-predictive-analytics-system
```
python unified_app.py
```
(Note: If unified_app.py is inside a subfolder, cd into that folder first.)

Once running, open in your browser:

Unified Dashboard & Prediction Tab: http://127.0.0.1:8000/dashboard/

Standalone Prediction Frontend: http://127.0.0.1:8000/app

Interactive API Docs (Swagger UI): http://127.0.0.1:8000/docs

### 2. Run Services Separately (Optional)
Start the FastAPI server from the Healthcare API folder:

cd "Healthcare API"
```
uvicorn Healthcare_api:app --reload
```
In another terminal, start the Dash dashboard from the Healthcare Dashboard folder:

cd "Healthcare Dashboard"
```
python dashboard.py
```
