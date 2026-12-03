"""
HEALTHCARE PREDICTIVE ANALYTICS DASHBOARD
Multi-Disease Healthcare Analytics | Heart Disease, Diabetes & Chronic Kidney Disease

Open:
    http://127.0.0.1:8050/

Project Overview:
    An interactive healthcare analytics dashboard that brings
    together data exploration and visualization for multiple
    diseases, including Cardiovascular Disease, Diabetes, and
    Chronic Kidney Disease.

    The dashboard provides disease-specific insights through
    interactive filters, statistical summaries, and visualizations.
    Separate classification models are implemented for selected
    diseases to support predictive analysis.

Technologies:
    Python, Pandas, NumPy, Scikit-learn,
    Dash, Dash Bootstrap Components, and Plotly.

The application is organized into sections:
    Imports -> Data Loading -> Preprocessing -> Model Training
    -> App Setup -> Layout -> Callbacks -> Run App.

"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================
from pathlib import Path
import dash_bootstrap_components as dbc
from dash import Dash, Input, Output, dcc, html
import numpy as np
import pandas as pd
import plotly.express as px
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,precision_recall_curve,
    average_precision_score,balanced_accuracy_score, classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ============================================================
# 2. LOAD DATA
# ============================================================

# --- Dataset 1: Heart Disease ---
HEART_FILE = Path(__file__).with_name("cardio_cleaned.csv")
if not HEART_FILE.exists():
    raise FileNotFoundError(f"Put cardio_cleaned.csv next to this script: {HEART_FILE}")
df_heart = pd.read_csv(HEART_FILE)

# --- Dataset 2: Diabetes ---
DATA_FILE = Path(__file__).with_name("diabetes_cleaned.csv")
if not DATA_FILE.exists():
    raise FileNotFoundError(f"Put diabetes_cleaned.csv next to this script: {DATA_FILE}")
df = pd.read_csv(DATA_FILE)
df["result"] = df["diabetes"].map({0: "No diabetes", 1: "Diabetes"})
df["hypertension_txt"] = df["hypertension"].map({0: "No", 1: "Yes"})
df["heart_disease_txt"] = df["heart_disease"].map({0: "No", 1: "Yes"})
OVERALL_RATE = df["diabetes"].mean()
# Fixed category order so charts always read from low to high.
ORDERS = {
    "age_group": ["<18", "18-30", "31-45", "46-60", "60+"],
    "bmi_category": ["Underweight", "Normal", "Overweight", "Obese"],
    "smoking_history": ["never", "former", "current", "unknown"],
    "gender": ["Female", "Male", "Other"],
    "hypertension_txt": ["No", "Yes"],
    "heart_disease_txt": ["No", "Yes"],
}
BREAKDOWNS = {
    "age_group": "Age group",
    "bmi_category": "BMI category",
    "smoking_history": "Smoking history",
    "gender": "Gender",
    "hypertension_txt": "Hypertension",
    "heart_disease_txt": "Heart disease",
}
def dropdown_options(column, all_label):
    """'All' plus the categories of a column, in the fixed order above."""
    return [{"label": all_label, "value": "All"}] + [
        {"label": c, "value": c} for c in ORDERS[column] if c in set(df[column])
    ]

# --- Dataset 3: Chronic Kidney Disease ---
KIDNEY_FILE = Path(__file__).with_name("kidney_cleaned.csv")
if not KIDNEY_FILE.exists():
    raise FileNotFoundError(f"Put kidney_cleaned.csv next to this script: {KIDNEY_FILE}")
df_kidney = pd.read_csv(KIDNEY_FILE)

# ============================================================
# 3. TRAIN A BASIC CLASSIFICATION MODEL
# ============================================================
# --- Dataset 1: Heart Disease ---
HEART_FULL_MODEL_PATH = Path(__file__).with_name(
    "cardio_logreg_full_features.joblib"
)

heart_full_bundle = joblib.load(HEART_FULL_MODEL_PATH)

model_heart_full = heart_full_bundle["model"]

heart_full_features = heart_full_bundle["features"]
HEART_DATA_PATH = Path(__file__).with_name("cardio_cleaned.csv")

df_heart_full = pd.read_csv(HEART_DATA_PATH)

df_heart_full = df_heart_full.drop(columns=[
    "age",
    "height_category",
    "weight_category",
    "ap_hi_category",
    "ap_lo_category",
    "ap_lo_original"
])

# Handle impossible height values exactly as in training
df_heart_full.loc[
    df_heart_full["height"] < 140, "height"
] = np.nan

# Calculate BMI
df_heart_full["bmi"] = (
    df_heart_full["weight"] /
    (df_heart_full["height"] / 100) ** 2
)

# Use the exact feature order saved with the model
X_heart_full = df_heart_full[heart_full_features]
y_heart_full = df_heart_full["cardio"]

# Same split settings used by your teammate
X_train_full, X_test_full, y_train_full, y_test_full = train_test_split(
    X_heart_full,
    y_heart_full,
    test_size=0.2,
    random_state=42,
    stratify=y_heart_full
)

# Predict probabilities using the new model
heart_full_prob = model_heart_full.predict_proba(
    X_test_full
)[:, 1]

# ROC curve and AUC for the new model
fpr_heart_full, tpr_heart_full, _ = roc_curve(
    y_test_full,
    heart_full_prob
)

auc_heart_full = roc_auc_score(
    y_test_full,
    heart_full_prob
)

precision_curve_h, recall_curve_h, _ = precision_recall_curve(
    y_test_full,
    heart_full_prob
)

average_precision_h = average_precision_score(
    y_test_full,
    heart_full_prob
)

pr_fig_heart = px.line(
    x=recall_curve_h,
    y=precision_curve_h,
    labels={
        "x": "Recall",
        "y": "Precision"
    }
)

pr_fig_heart.update_traces(
    line={"color": "#2ec4b6", "width": 3},
    name=f"Average Precision = {average_precision_h:.3f}"
)

pr_fig_heart.update_layout(
    title=f"Precision-Recall Curve (AP = {average_precision_h:.3f})",
    showlegend=True
)

pr_fig_heart.update_xaxes(range=[0, 1])
pr_fig_heart.update_yaxes(range=[0, 1.03])
thresholds_h = np.linspace(0.05, 0.95, 19)
threshold_results_h = []

for t in thresholds_h:
    pred_t = (heart_full_prob >= t).astype(int)
    threshold_results_h.append({
        "Threshold": t,
        "Precision": precision_score(
            y_test_full, pred_t, zero_division=0
        ),
        "Recall": recall_score(
            y_test_full, pred_t, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test_full, pred_t, zero_division=0
        )
    })

threshold_df_h = pd.DataFrame(threshold_results_h)
threshold_fig_heart = px.line(
    threshold_df_h,
    x="Threshold",
    y=["Precision", "Recall", "F1 Score"],
    labels={
        "Threshold": "Classification Threshold",
        "value": "Score",
        "variable": "Metric"
    },
    color_discrete_map={
        "Precision": "#1f77b4",
        "Recall": "#2ec4b6",
        "F1 Score": "#f6a34d"
    }
)

threshold_fig_heart.update_layout(
    title="Performance Metrics Across Thresholds",
    yaxis_range=[0, 1.03]
)

threshold_fig_heart.add_vline(
    x=0.5,
    line_dash="dash",
    line_color="#ef476f",
    annotation_text="Default Threshold"
)
heart_coefficients = model_heart_full.named_steps[
    "model"
].coef_[0]
feature_importance_df_h = pd.DataFrame({
    "Feature": heart_full_features,
    "Coefficient": heart_coefficients
})
feature_importance_df_h["Importance"] = (
    feature_importance_df_h["Coefficient"].abs()
)
feature_importance_df_h["Direction"] = np.where(
    feature_importance_df_h["Coefficient"] >= 0,
    "Positive",
    "Negative"
)
feature_importance_df_h = (
    feature_importance_df_h
    .nlargest(10, "Importance")
    .sort_values("Coefficient")
)
feature_importance_fig_h = px.bar(
    feature_importance_df_h,
    x="Coefficient",
    y="Feature",
    orientation="h",
    color="Direction",
    color_discrete_map={
        "Positive": "#ef476f",
        "Negative": "#1f77b4"
    },
    labels={
        "Coefficient": "Standardized Coefficient",
        "Feature": "Feature"
    },
    title="Top 10 Features Influencing the Model"
)

feature_importance_fig_h.update_layout(
    showlegend=True
)

feature_importance_fig_h.update_xaxes(
    zeroline=True,
    zerolinewidth=2
)

# --- Dataset 2: Diabetes ---
# 1. LOAD TEST PREDICTIONS
DIABETES_OUTPUT_DIR = Path(__file__).with_name(
    "diabetes_model_outputs"
)
DIABETES_PREDICTIONS_FILE = (
    DIABETES_OUTPUT_DIR / "diabetes_test_predictions.csv"
)
if not DIABETES_PREDICTIONS_FILE.exists():
    raise FileNotFoundError(
        f"Missing Diabetes predictions file: "
        f"{DIABETES_PREDICTIONS_FILE}"
    )
diabetes_predictions_df = pd.read_csv(
    DIABETES_PREDICTIONS_FILE
)
required_columns_diab = [
    "Actual",
    "Predicted",
    "Probability_Diabetes",
]
missing_columns_diab = [
    col for col in required_columns_diab
    if col not in diabetes_predictions_df.columns
]
if missing_columns_diab:
    raise ValueError(
        f"Missing Diabetes prediction columns: "
        f"{missing_columns_diab}"
    )
diabetes_feature_importance_df = pd.read_csv(
    DIABETES_OUTPUT_DIR / "diabetes_feature_importance.csv"
)
# 2. EXTRACT ACTUAL AND PREDICTED VALUES
y_test_diab_new = pd.to_numeric(
    diabetes_predictions_df["Actual"],
    errors="coerce"
)
test_predictions_diab_new = pd.to_numeric(
    diabetes_predictions_df["Predicted"],
    errors="coerce"
)
test_probability_diab_new = pd.to_numeric(
    diabetes_predictions_df["Probability_Diabetes"],
    errors="coerce"
)
if (
    y_test_diab_new.isna().any()
    or test_predictions_diab_new.isna().any()
    or test_probability_diab_new.isna().any()
):
    raise ValueError("Invalid values in Diabetes predictions.")
if not y_test_diab_new.isin([0, 1]).all():
    raise ValueError("Actual values must be 0 or 1.")
if not test_predictions_diab_new.isin([0, 1]).all():
    raise ValueError("Predicted values must be 0 or 1.")
if not test_probability_diab_new.between(0, 1).all():
    raise ValueError("Probabilities must be between 0 and 1.")
y_test_diab_new = y_test_diab_new.astype(int)
test_predictions_diab_new = test_predictions_diab_new.astype(int)
# 3. LOAD TRAINED GRADIENT BOOSTING MODEL
DIABETES_MODEL_FILE = (
    DIABETES_OUTPUT_DIR / "best_diabetes_model.joblib"
)
if not DIABETES_MODEL_FILE.exists():
    raise FileNotFoundError(
        f"Missing Diabetes model file: {DIABETES_MODEL_FILE}"
    )
diabetes_model_package = joblib.load(
    DIABETES_MODEL_FILE
)
model_diab_new = diabetes_model_package["model"]
MODEL_NAME_DIAB = diabetes_model_package["model_name"]
THRESHOLD_DIAB_NEW = diabetes_model_package["threshold"]
FEATURES_DIAB_NEW = diabetes_model_package["features"]
# 4. LOAD FEATURE IMPORTANCE
DIABETES_IMPORTANCE_FILE = (
    DIABETES_OUTPUT_DIR / "diabetes_feature_importance.csv"
)
if not DIABETES_IMPORTANCE_FILE.exists():
    raise FileNotFoundError(
        f"Missing Diabetes feature importance file: "
        f"{DIABETES_IMPORTANCE_FILE}"
    )
feature_importance_diab_new = pd.read_csv(
    DIABETES_IMPORTANCE_FILE
)
required_importance_columns = ["feature", "importance"]
if not all(
    col in feature_importance_diab_new.columns
    for col in required_importance_columns
):
    raise ValueError(
        "Invalid Diabetes feature importance file."
    )
feature_importance_diab_new = (
    feature_importance_diab_new
    .sort_values("importance", ascending=False)
    .reset_index(drop=True)
)
# 5. CALCULATE MODEL PERFORMANCE
accuracy_diab_new = accuracy_score(
    y_test_diab_new,
    test_predictions_diab_new
)
precision_diab_new = precision_score(
    y_test_diab_new,
    test_predictions_diab_new,
    zero_division=0
)
recall_diab_new = recall_score(
    y_test_diab_new,
    test_predictions_diab_new,
    zero_division=0
)
f1_diab_new = f1_score(
    y_test_diab_new,
    test_predictions_diab_new,
    zero_division=0
)
auc_diab_new = roc_auc_score(
    y_test_diab_new,
    test_probability_diab_new
)
pr_auc_diab_new = average_precision_score(
    y_test_diab_new,
    test_probability_diab_new
)
# 6. CONFUSION MATRIX AND SPECIFICITY
confusion_matrix_diab_new = confusion_matrix(
    y_test_diab_new,
    test_predictions_diab_new,
    labels=[0, 1]
)
tn_diab_new, fp_diab_new, fn_diab_new, tp_diab_new = (
    confusion_matrix_diab_new.ravel()
)
specificity_diab_new = (
    tn_diab_new / (tn_diab_new + fp_diab_new)
    if (tn_diab_new + fp_diab_new) > 0 else 0
)
# 7. ROC CURVE
fpr_diab_new, tpr_diab_new, roc_thresholds_diab_new = (
    roc_curve(
        y_test_diab_new,
        test_probability_diab_new
    )
)
# 8. PRECISION-RECALL CURVE
precision_curve_diab_new, recall_curve_diab_new, pr_thresholds_diab_new = (
    precision_recall_curve(
        y_test_diab_new,
        test_probability_diab_new
    )
)
# 9. BASELINE ACCURACY
BASELINE_ACCURACY_DIAB = (
    y_test_diab_new == 0
).mean()
# 10. CLASSIFICATION REPORT
classification_report_diab_new = classification_report(
    y_test_diab_new,
    test_predictions_diab_new,
    target_names=["No diabetes", "Diabetes"],
    output_dict=True,
    zero_division=0
)

# --- Dataset 3: Chronic Kidney Disease ---
KIDNEY_PREDICTIONS_FILE = Path(__file__).with_name(
    "ckd_test_predictions.csv"
)
if not KIDNEY_PREDICTIONS_FILE.exists():
    raise FileNotFoundError(
        f"Put ckd_test_predictions.csv next to this script: "
        f"{KIDNEY_PREDICTIONS_FILE}"
    )
kidney_predictions_df = pd.read_csv(KIDNEY_PREDICTIONS_FILE)
required_columns = [
    "Actual",
    "Predicted",
    "Probability_CKD"
]
missing_columns = [
    col for col in required_columns
    if col not in kidney_predictions_df.columns
]
if missing_columns:
    raise ValueError(
        f"Missing columns in CKD predictions file: {missing_columns}"
    )
y_test_k = kidney_predictions_df["Actual"].map({
    "No CKD": 0,
    "CKD": 1
})
test_probability_kidney = pd.to_numeric(
    kidney_predictions_df["Probability_CKD"],
    errors="coerce"
)
if y_test_k.isna().any() or test_probability_kidney.isna().any():
    raise ValueError("Invalid values in CKD test predictions.")
fpr_k, tpr_k, roc_thresholds_k = roc_curve(
    y_test_k,
    test_probability_kidney
)
auc_kidney = roc_auc_score(
    y_test_k,
    test_probability_kidney
)
# ADDITIONAL CKD EVALUATION METRICS
# Precision-Recall Curve
precision_k, recall_k, pr_thresholds_k = precision_recall_curve(
    y_test_k,
    test_probability_kidney
)
average_precision_kidney = average_precision_score(
    y_test_k,
    test_probability_kidney
)
# Threshold Analysis
threshold_values_k = np.linspace(0.05, 0.95, 19)

threshold_metrics_k = []

for t in threshold_values_k:
    temp_predictions = (
        test_probability_kidney >= t
    ).astype(int)

    threshold_metrics_k.append({
        "Threshold": t,
        "Precision": precision_score(
            y_test_k, temp_predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test_k, temp_predictions, zero_division=0
        ),
        "F1-Score": f1_score(
            y_test_k, temp_predictions, zero_division=0
        )
    })

threshold_metrics_df_k = pd.DataFrame(threshold_metrics_k)

# ============================================================
# 4. DASH APP + UNIFIED PREMIUM DESIGN SYSTEM
# ============================================================
FONT_URL = (
    "https://fonts.googleapis.com/css2?"
    "family=IBM+Plex+Sans:wght@400;500;600;700;800&display=swap"
)
app = Dash(
    __name__,
    requests_pathname_prefix="/dashboard/",
    external_stylesheets=[dbc.themes.FLATLY, FONT_URL]
)
app.title = "Health Intelligence Dashboard"
BG = "#0B1220"
CARD_BG = "#151F32"
CARD_BG_HOVER = "#1B2940"
BORDER = "#26354B"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
GRID = "#26354B"
WHITE = "#FFFFFF"
# Main accent colors
BLUE = "#60A5FA"
TEAL = "#34D399"
RED = "#FB7185"
PURPLE = "#A78BFA"
CYAN = "#22D3EE"
AMBER = "#FBBF24"
# Compatibility aliases for existing code
DARK = TEXT
PAPER = CARD_BG
LINE = BORDER
PAGE_BG = BG
INK = TEXT
ACCENT = TEAL
HEALTHY = CYAN
DIABETIC = RED
MUTED_DIAB = MUTED
MUTED_HEART = MUTED
KIDNEY_HEALTHY = TEAL
KIDNEY_DISEASE = RED
KIDNEY_ACCENT = PURPLE
KIDNEY_MUTED = MUTED
# Heart Disease
RESULT_COLORS_HEART = {
    "No Cardiovascular Disease": TEAL,
    "Cardiovascular Disease": RED
}
HEART_COLORWAY = [
    TEAL, RED, BLUE, PURPLE, AMBER, CYAN
]
# Diabetes
RESULT_COLORS_DIAB = {
    "No diabetes": CYAN,
    "Diabetes": RED
}
DIAB_COLORWAY = [
    CYAN, RED, TEAL, AMBER, PURPLE, BLUE
]
# Chronic Kidney Disease
RESULT_COLORS_KIDNEY = {
    "Healthy": TEAL,
    "CKD": RED
}
KIDNEY_COLORWAY = [
    PURPLE, TEAL, RED, CYAN, AMBER, BLUE
]
PANEL_STYLE = {
    "background": CARD_BG,
    "border": f"1px solid {BORDER}",
    "borderRadius": "16px",
    "padding": "20px",
    "height": "100%",
    "boxShadow": "0 8px 24px rgba(0,0,0,0.18)",
    "transition": "all 0.25s ease"
}
PANEL_HEART = PANEL_STYLE
PANEL_DIAB = PANEL_STYLE
def metric_card_base(title, value_id, accent=TEAL, hint=None):
    children = [
        html.Div(
            style={
                "width": "38px",
                "height": "4px",
                "background": accent,
                "borderRadius": "10px",
                "marginBottom": "16px",
                "boxShadow": f"0 0 12px {accent}55"}),
        html.Div(
            title,
            style={
                "fontSize": "11px",
                "fontWeight": "700",
                "textTransform": "uppercase",
                "letterSpacing": "1.1px",
                "color": MUTED,
                "marginBottom": "8px"}),
        html.H3(
            id=value_id,
            children="—",
            style={
                "fontWeight": "800",
                "fontSize": "30px",
                "color": TEXT,
                "margin": "0",
                "letterSpacing": "-0.7px"})]
    if hint:
        children.append(
            html.Div(
                hint,
                style={
                    "fontSize": "12px",
                    "color": MUTED,
                    "marginTop": "8px"}))
    return html.Div(children, style=PANEL_STYLE)
# Keep existing function names for compatibility
def metric_card_heart(title, value_id, accent=BLUE):
    return metric_card_base(title, value_id, accent)
def metric_card_diab(title, value_id, color=ACCENT, hint=None):
    return metric_card_base(title, value_id, color, hint)
def metric_card_kidney(title, component_id, color):
    return metric_card_base(title, component_id, color)
def chart_panel_base(title, subtitle, graph_id, height=340):
    return html.Div([
        html.Div(
            title,
            style={
                "fontWeight": "750",
                "fontSize": "16px",
                "color": TEXT,
                "marginBottom": "5px"}),
        html.P(
            subtitle,
            style={
                "color": MUTED,
                "fontSize": "12px",
                "lineHeight": "1.6",
                "marginBottom": "12px"}),
        dcc.Graph(
            id=graph_id,
            style={"height": f"{height}px"},
            config={
                "displayModeBar": True,
                "displaylogo": False,
                "responsive": True,
                "modeBarButtonsToRemove": [
                    "lasso2d",
                    "select2d"]})], style=PANEL_STYLE)
# Keep existing function names and signatures
def chart_panel_heart(title, subtitle, graph_id, height=340):
    return chart_panel_base(title, subtitle, graph_id, height)
def chart_panel_diab(title, subtitle, graph_id, height=340):
    return chart_panel_base(title, subtitle, graph_id, height)
def chart_panel_kidney(title, subtitle, graph_id):
    return chart_panel_base(title, subtitle, graph_id, 340)
def format_chart_base(fig, colorway=None):
    if colorway is None:
        colorway = [TEAL, BLUE, RED, PURPLE, CYAN, AMBER]
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font={
            "family": "IBM Plex Sans, Arial, sans-serif",
            "color": TEXT,
            "size": 13,  
        },
        margin={"l": 50, "r": 30, "t": 40, "b": 55},  
        colorway=colorway,
        legend={
            "orientation": "h",
            "y": -0.22,
            "x": 0,
            "title": None,
            "font": {"size": 12, "color": TEXT},  
            "bgcolor": "rgba(0,0,0,0)",
        },
        hoverlabel={
            "bgcolor": "#0F172A",
            "bordercolor": TEAL,
            "font": {
                "family": "IBM Plex Sans, Arial, sans-serif",
                "color": WHITE,
                "size": 13,
            },
        },
        hovermode="closest",)
    fig.update_xaxes(
        showgrid=False,
        showline=True,
        linecolor=BORDER,
        linewidth=1.2,
        tickfont={"color": TEXT, "size": 12},  
        title_font={"color": TEXT, "size": 13},
        zeroline=False,)
    fig.update_yaxes(
        showgrid=True,
        gridcolor=GRID,
        gridwidth=0.8,
        tickfont={"color": TEXT, "size": 12},
        title_font={"color": TEXT, "size": 13},
        zeroline=False,)
    fig.update_traces(
        selector=dict(type="pie"),
        textfont={"size": 13, "color": "#0B1220"},
        textinfo="percent+label",)
    return fig
# Dataset-specific wrappers
def format_chart_heart(fig):
    return format_chart_base(fig, HEART_COLORWAY)
def format_chart_diab(fig):
    return format_chart_base(fig, DIAB_COLORWAY)
def format_chart_kidney(fig):
    return format_chart_base(fig, KIDNEY_COLORWAY)
def empty_figure_diab(message="No patients match these filters"):
    fig = px.scatter()
    fig.add_annotation(
        text=message,
        showarrow=False,
        font={
            "size": 14,
            "color": MUTED})
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return format_chart_diab(fig)
app.index_string = app.index_string.replace(
    "</head>",
    f"""
    <style>
        /* Main Page */
        body {{
            background: {BG};
            color: {TEXT};
            font-family: 'IBM Plex Sans', Arial, sans-serif;}}
        .container-fluid {{
            background: {BG};}}
        /* Dashboard Tabs */
        .dashboard-tabs {{
            border-bottom: 1px solid {BORDER};
            margin-bottom: 24px;
            gap: 8px;}}
        .dashboard-tab {{
            border: 0 !important;
            background: transparent !important;
            padding: 15px 22px !important;
            font-weight: 600;
            color: {MUTED} !important;
            transition: all 0.2s ease;}}
        .dashboard-tab:hover {{
            color: {TEXT} !important;}}
        .dashboard-tab--selected {{
            border-bottom: 3px solid {TEAL} !important;
            color: {TEAL} !important;
            font-weight: 700;}}
        /* Labels */
        label, .form-label {{
            color: {TEXT} !important;
            font-weight: 600;
            font-size: 13px;
            margin-bottom: 6px;}}
        .dash-dropdown,
        .dash-dropdown *,
        [class*="dash-dropdown"],
        [class*="dash-dropdown"] * {{
            color: #0F172A !important;}}
        .dash-dropdown [class*="control"],
        .dash-dropdown [class*="menu"],
        .dash-dropdown [class*="option"],
        .dash-dropdown input {{
            background-color: #FFFFFF !important;
            color: #0F172A !important;}}
        .dash-dropdown [class*="option"]:hover {{
            background-color: #E2E8F0 !important;
            color: #0F172A !important;}}
        /* Sliders & RangeSlider */
        .rc-slider-track {{
            background-color: {TEAL} !important;
        }}
        .rc-slider-handle,
        .rc-slider-dot-active {{
            border-color: {TEAL} !important;
            background-color: {CARD_BG} !important;
        }}
        [class*="slider"] [class*="mark"],
        [class*="slider"] [class*="Mark"],
        [class*="Slider"] [class*="mark"],
        [class*="Slider"] [class*="Mark"],
        .rc-slider-mark-text,
        .rc-slider-mark span,
        [class*="rc-slider"] span {{
            color: #F1F5F9 !important;
            font-size: 12px !important;
            font-weight: 600 !important;
            opacity: 1 !important;
        }}
        .rc-slider-mark-text-active,
        [class*="mark-active"],
        [class*="Mark"][class*="active"] {{
            color: #FFFFFF !important;
            font-weight: 700 !important;
        }}
        /* Tooltips*/
        [class*="slider"] [class*="tooltip"],
        [class*="slider"] [class*="Tooltip"],
        [class*="Slider"] [class*="tooltip"],
        [class*="Slider"] [class*="Tooltip"],
        .rc-slider-tooltip,
        .rc-slider-tooltip-inner {{
            background-color: #0F172A !important;
            background: #0F172A !important;
            color: {WHITE} !important;
            border: 1px solid {TEAL} !important;
            font-weight: 800 !important;
            font-size: 12px !important;
            padding: 4px 8px !important;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.45) !important;
        }}
        [class*="slider"] [class*="tooltip"] *,
        [class*="slider"] [class*="Tooltip"] *,
        .rc-slider-tooltip *,
        [class*="rc-slider"] [class*="tooltip"] *,
        [class*="rc-slider"] [class*="Tooltip"] * {{
            color: {WHITE} !important;
            background-color: transparent !important;
        }}
        /* Number Inputs */
        input[type=number] {{
            width: 100%;
            padding: 9px 12px;
            border-radius: 8px;
            border: 1px solid {BORDER};
            background: {CARD_BG};
            color: {TEXT};
        }}
        input[type=number]:focus {{
            outline: none;
            border-color: {TEAL};
        }}
        /* Scrollbar */
        ::-webkit-scrollbar {{
            width: 8px;
            height: 8px;
        }}
        ::-webkit-scrollbar-track {{
            background: {BG};
        }}
        ::-webkit-scrollbar-thumb {{
            background: {BORDER};
            border-radius: 10px;
        }}
        ::-webkit-scrollbar-thumb:hover {{
            background: {MUTED};
        }}
        .dash-slider-mark,
        .dash-slider-mark-outside-selection,
        .dash-slider-mark *,
        .dash-slider-mark-outside-selection * {{
            color: #F1F5F9 !important;
            font-size: 12px !important;
            font-weight: 600 !important;
            opacity: 1 !important;
        }}
        .dash-slider-mark:not(.dash-slider-mark-outside-selection) {{
            color: {TEAL} !important;
            font-weight: 700 !important;
        }}
    
    </style>
    </head>
    """
)

# ============================================================
# 5. DASHBOARD LAYOUT
# ============================================================
# --- Dataset 1: Heart Disease ---
overview_tab_heart = html.Div([
    html.Div([
        dbc.Row([
            dbc.Col([
                html.Label("Gender", style={"fontWeight": "600", "marginBottom": "8px"}),
                dcc.Dropdown(
                    id="heart-gender-filter",
                    options=[
                        {"label": "All genders", "value": "All"},
                        {"label": "Female", "value": 1},
                        {"label": "Male", "value": 2},
                    ],
                    value="All",
                    clearable=False,
                ),
            ], lg=5),
            dbc.Col([
                html.Label("Age Range", style={"fontWeight": "600", "marginBottom": "8px"}),
                dcc.RangeSlider(
                    id="heart-age-slider",
                    min=int(df_heart["age_years"].min()),
                    max=int(df_heart["age_years"].max()),
                    value=[
                        int(df_heart["age_years"].min()),
                        int(df_heart["age_years"].max())
                    ],
                    step=1,
                    tooltip={"placement": "bottom", "always_visible": True},
                ),
            ], lg=7),
        ], align="center"),
    ], style={**PANEL_HEART, "marginBottom": "20px"}),
    dbc.Row([
        dbc.Col(
            metric_card_heart("Total Patients", "heart-patients-kpi", BLUE),
            lg=3, sm=6, className="mb-3"
        ),
        dbc.Col(
            metric_card_heart("Disease Rate", "heart-disease-kpi", RED),
            lg=3, sm=6, className="mb-3"
        ),
        dbc.Col(
            metric_card_heart("Average Age", "heart-age-kpi", TEAL),
            lg=3, sm=6, className="mb-3"
        ),
        dbc.Col(
            metric_card_heart("Average Systolic BP", "heart-bp-kpi", "#f6a34d"),
            lg=3, sm=6, className="mb-3"
        ),
    ]),
    dbc.Row([
        dbc.Col(
            chart_panel_heart(
                "Cardiovascular Disease Distribution",
                "Proportion of patients with and without cardiovascular disease",
                "heart-cardio-pie"
            ),
            lg=5, className="mb-3"
        ),
        dbc.Col(
            chart_panel_heart(
                "Age Distribution",
                "Distribution of patients across different ages",
                "heart-age-hist"
            ),
            lg=7, className="mb-3"
        ),
    ]),
    dbc.Row([
        dbc.Col(
            chart_panel_heart(
                "Blood Pressure vs. Disease Status",
                "Comparison of systolic blood pressure between the two groups",
                "heart-bp-box"
            ),
            lg=7, className="mb-3"
        ),
        dbc.Col(
            chart_panel_heart(
                "Cholesterol Levels",
                "Cholesterol categories by cardiovascular disease status",
                "heart-cholesterol-count"
            ),
            lg=5, className="mb-3"
        ),
    ]),
    dbc.Row([
        dbc.Col(
            chart_panel_heart(
                "BMI Distribution",
                "BMI distribution among patients by disease status",
                "heart-bmi-hist"
            ),
            lg=6, className="mb-3"
        ),
        dbc.Col(
            chart_panel_heart(
                "Age vs. Systolic Blood Pressure",
                "Relationship between age and systolic blood pressure",
                "heart-age-bp-scatter"
            ),
            lg=6, className="mb-3"
        ),
    ]),
    dbc.Row([
        dbc.Col(
            chart_panel_heart(
                "Disease Rate by Age Group",
                "Percentage of patients with cardiovascular disease in each age group",
                "heart-age-disease-rate"
            ),
            lg=6, className="mb-3"
        ),
        dbc.Col(
            chart_panel_heart(
                "BMI by Disease Status",
                "Comparison of BMI distribution using violin plots",
                "heart-bmi-violin"
            ),
            lg=6, className="mb-3"
        ),
    ]),
    dbc.Row([
        dbc.Col(
            chart_panel_heart(
                "Health Indicators Correlation",
                "Correlation between numerical health indicators and cardiovascular disease",
                "heart-correlation-heatmap",
                height=450
            ),
            lg=12, className="mb-3"
        ),
    ]),

])
model_tab_heart = html.Div([
    # Heart Model Header
    html.Div([
        dbc.Row([
            dbc.Col([
                html.H4(
                    "Cardiovascular Disease Prediction Model",
                    className="fw-bold mb-1"
                ),
                html.P(
                    "Logistic Regression Classifier",
                    style={
                        "fontSize": "13px",
                        "color": MUTED_HEART,
                        "marginBottom": 0
                    }
                ),
            ], md=8),

            dbc.Col([
                html.Div(
                    "LOGISTIC REGRESSION",
                    className="text-center fw-bold",
                    style={
                        "backgroundColor": "#e8f4f3",
                        "color": TEAL,
                        "padding": "12px",
                        "borderRadius": "10px",
                        "fontSize": "12px",
                        "letterSpacing": "0.5px"
                    }
                )
            ], md=4),
        ], align="center"),

    ], style={
        **PANEL_HEART,
        "padding": "20px",
        "marginBottom": "18px"
    }),
    # Decision threshold
    html.Div([
        dbc.Row([
            dbc.Col([
                html.H5("Decision Threshold", className="fw-bold mb-1"),
                html.P("Adjust the threshold used to classify patients based on predicted probabilities.", style={"fontSize": "13px", "color": MUTED_HEART, "marginBottom": 0}),
            ], lg=5),
            dbc.Col(
                dcc.Slider(
                    id="heart-threshold-slider",
                    min=0.1, max=0.9, step=0.05, value=0.5,
                    marks={0.1: "0.1", 0.3: "0.3", 0.5: "0.5", 0.7: "0.7", 0.9: "0.9"},
                    tooltip={"placement": "bottom", "always_visible": True},
                ), lg=7, className="pt-3"
            ),
        ], align="center"),
    ], style={**PANEL_HEART, "marginBottom": "18px"}),

    # Model metrics
    dbc.Row([
        dbc.Col(metric_card_heart("Accuracy", "heart-accuracy-kpi", BLUE), lg=3, sm=6, className="mb-3"),
        dbc.Col(metric_card_heart("Precision", "heart-precision-kpi", TEAL), lg=3, sm=6, className="mb-3"),
        dbc.Col(metric_card_heart("Recall", "heart-recall-kpi", "#f6a34d"), lg=3, sm=6, className="mb-3"),
        dbc.Col(metric_card_heart("F1 Score", "heart-f1-kpi", RED), lg=3, sm=6, className="mb-3"),
    ]),

    html.P(
        f"Metrics are calculated on the held-out test set. ROC-AUC = {auc_heart_full:.3f}. ROC-AUC does not depend on the selected threshold."
    ),

    # Evaluation charts
    dbc.Row([
        dbc.Col(chart_panel_heart("Confusion Matrix", "Actual versus predicted cardiovascular disease classes", "heart-confusion-heatmap"), lg=5, className="mb-3"),
        dbc.Col(chart_panel_heart("ROC Curve", "True Positive Rate vs. False Positive Rate", "heart-roc-line"), lg=7, className="mb-3"),
    ]),
    dbc.Row([
        dbc.Col(chart_panel_heart("Predicted Probabilities", "Predicted probabilities grouped by actual outcome", "heart-prob-hist"), className="mb-3"),
    ]),
    dbc.Row([
        dbc.Col(
            chart_panel_heart(
                "Precision-Recall Curve",
                "Precision versus Recall for different classification thresholds",
                "heart-pr-curve"
            ),
            lg=6,
            className="mb-3"
        ),

        dbc.Col(
            chart_panel_heart(
                "Threshold Analysis",
                "Performance metrics across different classification thresholds",
                "heart-threshold-analysis"
            ),
            lg=6,
            className="mb-3"
        ),
    ]),

    dbc.Row([
        dbc.Col(
            chart_panel_heart(
                "Feature Importance",
                "Top features based on Logistic Regression coefficients",
                "heart-feature-importance"
            ),
            className="mb-3"
        ),
    ]),
])
heart_full_tab = html.Div([
    dcc.Tabs(
        id="heart-sub-tabs",
        value="heart-explore",
        className="dashboard-tabs",
        children=[
            dcc.Tab(
                label="Explore Data",
                value="heart-explore",
                children=overview_tab_heart,
                className="dashboard-tab",
                selected_className="dashboard-tab--selected"
            ),
            dcc.Tab(
                label="Evaluate Model",
                value="heart-evaluate",
                children=model_tab_heart,
                className="dashboard-tab",
                selected_className="dashboard-tab--selected"
            ),
        ]
    )
])

# --- Dataset 2: Diabetes ---
def field_diab(label, control, md=4):
    return dbc.Col([html.Label(label, style={"fontSize": "13px", "fontWeight": "600", "color": MUTED_DIAB, "marginBottom": "6px"}), control], md=md, className="mb-3")
explore_tab_diab = html.Div([
    html.Div(
        dbc.Row([
            field_diab(
                "Gender",
                dcc.Dropdown(
                    id="diab-gender-filter",
                    options=dropdown_options("gender", "All genders"),
                    value="All",
                    clearable=False
                )
            ),
            field_diab(
                "Age Group",
                dcc.Dropdown(
                    id="diab-age-filter",
                    options=dropdown_options("age_group", "All ages"),
                    value="All",
                    clearable=False
                )
            ),
            field_diab(
                "BMI Category",
                dcc.Dropdown(
                    id="diab-bmi-filter",
                    options=dropdown_options("bmi_category", "All BMI categories"),
                    value="All",
                    clearable=False
                )
            ),
        ]),
        style={**PANEL_DIAB, "height": "auto", "marginBottom": "18px"}
    ),
    dbc.Row([
        dbc.Col(
            metric_card_diab(
                "Patients in View",
                "diab-patients-kpi",
                ACCENT,
                "After applying filters"
            ),
            lg=3, sm=6, className="mb-3"
        ),
        dbc.Col(
            metric_card_diab(
                "Diabetes Rate",
                "diab-rate-kpi",
                DIABETIC,
                f"Overall rate: {OVERALL_RATE:.1%}"
            ),
            lg=3, sm=6, className="mb-3"
        ),
        dbc.Col(
            metric_card_diab(
                "Average HbA1c",
                "diab-hba1c-kpi",
                AMBER,
                "Measured in %"
            ),
            lg=3, sm=6, className="mb-3"
        ),
        dbc.Col(
            metric_card_diab(
                "Average Blood Glucose",
                "diab-glucose-kpi",
                HEALTHY,
                "Measured in mg/dL"
            ),
            lg=3, sm=6, className="mb-3"
        ),
    ]),
    dbc.Row([
        dbc.Col(
            chart_panel_diab(
                "Diabetes Distribution",
                "Proportion of patients with and without diabetes",
                "diab-class-pie"
            ),
            lg=4, className="mb-3"
        ),
        dbc.Col(
            chart_panel_diab(
                "HbA1c Distribution by Outcome",
                "Comparison of HbA1c levels between both groups",
                "diab-hba1c-hist"
            ),
            lg=8, className="mb-3"
        ),
    ]),
    dbc.Row([
        dbc.Col(
            chart_panel_diab(
                "Blood Glucose vs. HbA1c",
                "Relationship between two important diabetes indicators",
                "diab-glucose-scatter",
                height=370
            ),
            lg=7, className="mb-3"
        ),

        dbc.Col(
            html.Div([
                html.H5(
                    "Diabetes Rate by Group",
                    style={"fontWeight": "600", "fontSize": "16px"}
                ),
                html.P(
                    "Compare diabetes prevalence across patient groups",
                    style={
                        "color": MUTED_DIAB,
                        "fontSize": "13px"
                    }
                ),
                dcc.Dropdown(
                    id="diab-breakdown-select",
                    options=[
                        {"label": v, "value": k}
                        for k, v in BREAKDOWNS.items()
                    ],
                    value="age_group",
                    clearable=False,
                    className="mb-2"
                ),
                dcc.Graph(
                    id="diab-breakdown-bar",
                    style={"height": "285px"},
                    config={"displayModeBar": False, "responsive": True}
                )
            ], style=PANEL_DIAB),
            lg=5, className="mb-3"
        ),
    ]),
    dbc.Row([
        dbc.Col(
            chart_panel_diab(
                "BMI Distribution by Diabetes Status",
                "Violin plot showing BMI distribution and density",
                "diab-bmi-violin"
            ),
            lg=6, className="mb-3"
        ),
        dbc.Col(
            chart_panel_diab(
                "Risk Score by Outcome",
                "Comparison of calculated risk scores between both groups",
                "diab-risk-score-box"
            ),
            lg=6, className="mb-3"
        ),
    ]),

    dbc.Row([
        dbc.Col(
            chart_panel_diab(
                "Diabetes Rate by Smoking History",
                "Comparison of diabetes prevalence across smoking groups",
                "diab-smoking-rate"
            ),lg=6, className="mb-3"),
        dbc.Col(chart_panel_diab(
                "Diabetes Rate by Health Conditions",
                "How hypertension and heart disease coexist with diabetes",
                "diab-comorbidity-rate"),lg=6, className="mb-3"),]),
    dbc.Row([dbc.Col(chart_panel_diab("Health Indicators Correlation",
                "Strength and direction of relationships between numerical variables",
                "diab-correlation-heatmap",height=450),lg=12, className="mb-3"),]),])
model_tab_diab = html.Div([
    # MODEL INFORMATION
    html.Div([
        dbc.Row([
            dbc.Col([
                html.H4(
                    "Diabetes Prediction Model",
                    className="fw-bold mb-1"
                ),
                html.P(
                    "Gradient Boosting Classifier",
                    style={
                        "color": MUTED_DIAB,
                        "fontSize": "14px",
                        "marginBottom": 0
                    }
                ),
            ], md=8),
            dbc.Col([
                html.Div(
                    "GRADIENT BOOSTING",
                    className="text-center fw-bold",
                    style={
                        "backgroundColor": "#e8f3f3",
                        "color": ACCENT,
                        "padding": "10px",
                        "borderRadius": "10px",
                        "fontSize": "12px",
                    }
                )
            ], md=4),
        ], align="center")
    ], style={**PANEL_DIAB, "marginBottom": "16px"}),
    # DECISION THRESHOLD
    html.Div([
        dbc.Row([
            dbc.Col([
                html.H5(
                    "Decision Threshold",
                    className="fw-bold mb-1"
                ),
                html.P(
                    "Predict diabetes when the estimated probability "
                    "reaches or exceeds the selected threshold.",
                    style={
                        "fontSize": "13px",
                        "color": MUTED_DIAB,
                        "marginBottom": 0
                    }
                ),
            ], lg=5),
            dbc.Col([
                dcc.Slider(
                    id="diab-threshold-slider",
                    min=0.05,
                    max=0.95,
                    step=0.05,
                    value=THRESHOLD_DIAB_NEW,
                    marks={
                        0.05: "0.05",
                        0.20: "0.20",
                        0.35: "0.35",
                        0.50: "0.50",
                        0.70: "0.70",
                        0.95: "0.95",
                    },
                    tooltip={
                        "placement": "bottom",
                        "always_visible": True
                    },
                )
            ], lg=7, className="pt-3"),
        ], align="center")
    ], style={
        **PANEL_DIAB,
        "height": "auto",
        "marginBottom": "16px"
    }),
    # PERFORMANCE KPI CARDS
    dbc.Row([
        dbc.Col(
            metric_card_diab(
                "Accuracy",
                "diab-accuracy-kpi",
                ACCENT,
                "Overall correct predictions"
            ),
            lg=2, md=4, sm=6, className="mb-3"
        ),
        dbc.Col(
            metric_card_diab(
                "Precision",
                "diab-precision-kpi",
                HEALTHY,
                "Correct positive predictions"
            ),
            lg=2, md=4, sm=6, className="mb-3"
        ),
        dbc.Col(
            metric_card_diab(
                "Recall",
                "diab-recall-kpi",
                DIABETIC,
                "Diabetes cases detected"
            ),
            lg=2, md=4, sm=6, className="mb-3"
        ),
        dbc.Col(
            metric_card_diab(
                "F1-Score",
                "diab-f1-kpi",
                AMBER,
                "Precision and recall balance"
            ),
            lg=2, md=4, sm=6, className="mb-3"
        ),
        dbc.Col(
            metric_card_diab(
                "ROC-AUC",
                "diab-auc-kpi",
                ACCENT,
                "Discrimination performance"
            ),
            lg=2, md=4, sm=6, className="mb-3"
        ),
        dbc.Col(
            metric_card_diab(
                "Specificity",
                "diab-specificity-kpi",
                HEALTHY,
                "Non-diabetes cases identified"
            ),
            lg=2, md=4, sm=6, className="mb-3"
        ),
    ]),
    # CLASSIFICATION PERFORMANCE
    dbc.Row([
        dbc.Col(
            chart_panel_diab(
                "Confusion Matrix",
                "Actual versus predicted diabetes cases",
                "diab-confusion-heatmap"
            ),
            lg=5, className="mb-3"
        ),
        dbc.Col(
            chart_panel_diab(
                "ROC Curve",
                "True positive rate versus false positive rate",
                "diab-roc-line"
            ),
            lg=7, className="mb-3"
        ),
    ]),
    # PRECISION - RECALL ANALYSIS
    dbc.Row([
        dbc.Col(
            chart_panel_diab(
                "Precision-Recall Curve",
                "Trade-off between precision and recall",
                "diab-pr-curve"
            ),
            lg=7, className="mb-3"
        ),
        dbc.Col(
            chart_panel_diab(
                "Prediction Probability Distribution",
                "Probability distribution by actual class",
                "diab-prob-hist"
            ),
            lg=5, className="mb-3"
        ),
    ]),
    # FEATURE IMPORTANCE
    dbc.Row([
        dbc.Col(
            chart_panel_diab(
                "Feature Importance",
                "Most influential features used by Gradient Boosting",
                "diab-importance-bar"
            ),
            lg=12, className="mb-3"
        ),
    ]),
    # MODEL CALIBRATION AND ERROR ANALYSIS
    dbc.Row([
        dbc.Col(
            chart_panel_diab(
                "Calibration Curve",
                "Agreement between predicted probabilities and observed outcomes",
                "diab-calibration-curve"
            ),
            lg=6, className="mb-3"
        ),
        dbc.Col(
            chart_panel_diab(
                "Classification Report",
                "Precision, recall and F1-score for each class",
                "diab-classification-report"
            ),
            lg=6, className="mb-3"
        ),
    ]),
    dbc.Row([
        dbc.Col(
            chart_panel_diab(
                "Prediction Error Analysis",
                "Distribution of correct and incorrect predictions",
                "diab-error-analysis"
            ),
            lg=12, className="mb-3"
        ),

    ]),
])

diab_full_tab = html.Div([
    dcc.Tabs(
        id="diab-sub-tabs",
        value="diab-explore",
        className="dashboard-tabs",
        children=[
            dcc.Tab(label="Explore Data", value="diab-explore", children=explore_tab_diab, className="dashboard-tab", selected_className="dashboard-tab--selected"),
            dcc.Tab(label="Evaluate Model", value="diab-evaluate", children=model_tab_diab, className="dashboard-tab", selected_className="dashboard-tab--selected"),
        ]
    )
])

# --- Dataset 3: Chronic Kidney Disease ---
explore_tab_kidney = html.Div([
    html.Div([
        dbc.Row([
            dbc.Col([
                html.Label("Age Group", className="fw-bold mb-2"),
                dcc.Dropdown(
                    id="kidney-age-filter",
                    options=[
                        {"label": "All age groups", "value": "All"}
                    ] + [
                        {
                            "label": group.replace("_", " ").title(),
                            "value": group
                        }
                        for group in [
                            "child", "young_adult",
                            "middle_aged", "senior"
                        ]
                        if group in df_kidney["Age_Group"].unique()
                    ],
                    value="All",
                    clearable=False,
                ),
            ], md=5, className="mb-3"),

            dbc.Col([
                html.Label("Minimum Age", className="fw-bold mb-2"),
                dcc.Slider(
                    id="kidney-age-slider",
                    min=int(df_kidney["Age"].min()),
                    max=int(df_kidney["Age"].max()),
                    step=1,
                    value=int(df_kidney["Age"].min()),
                    marks={
                        i: str(i)
                        for i in range(
                            int(df_kidney["Age"].min()),
                            int(df_kidney["Age"].max()) + 1,
                            10
                        )
                    },
                    tooltip={
                        "placement": "bottom",
                        "always_visible": False
                    },
                ),
            ], md=7, className="mb-3"),

        ], align="center")
    ], style={**PANEL_DIAB, "marginBottom": "18px"}),
    dbc.Row([
        dbc.Col(
            metric_card_diab(
                "Patients in View",
                "kidney-patients-kpi",
                ACCENT
            ),
            lg=3, sm=6, className="mb-3"
        ),
        dbc.Col(
            metric_card_diab(
                "CKD Rate",
                "kidney-rate-kpi",
                DIABETIC
            ),
            lg=3, sm=6, className="mb-3"
        ),
        dbc.Col(
            metric_card_diab(
                "Average Age",
                "kidney-age-kpi",
                AMBER
            ),
            lg=3, sm=6, className="mb-3"
        ),
        dbc.Col(
            metric_card_diab(
                "Average Serum Creatinine",
                "kidney-creatinine-kpi",
                HEALTHY
            ),
            lg=3, sm=6, className="mb-3"
        ),
    ]),
    dbc.Row([
        dbc.Col(
            chart_panel_diab(
                "CKD Outcomes",
                "Distribution of patients with and without kidney disease",
                "kidney-class-pie"
            ),
            lg=5, className="mb-3"
        ),
        dbc.Col(
            chart_panel_diab(
                "Age Distribution",
                "Patient age distribution by CKD outcome",
                "kidney-age-hist"
            ),
            lg=7, className="mb-3"
        ),
    ]),
    dbc.Row([
        dbc.Col(
            chart_panel_diab(
                "Age vs. Serum Creatinine",
                "Relationship between patient age and creatinine level",
                "kidney-age-creatinine-scatter"
            ),
            lg=7, className="mb-3"
        ),
        dbc.Col(
            chart_panel_diab(
                "Patients by Age Group",
                "Number of CKD and non-CKD patients in each age group",
                "kidney-age-group-count"
            ),
            lg=5, className="mb-3"
        ),
    ]),
    dbc.Row([
        dbc.Col(
            chart_panel_diab(
                "Blood Urea by CKD Outcome",
                "Comparison of blood urea levels between patient groups",
                "kidney-urea-box"
            ),
            lg=6, className="mb-3"
        ),
        dbc.Col(
            chart_panel_diab(
                "Hemoglobin by CKD Outcome",
                "Comparison of hemoglobin levels between patient groups",
                "kidney-hemoglobin-box"
            ),
            lg=6, className="mb-3"
        ),
    ]),
    dbc.Row([
        dbc.Col(
            chart_panel_diab(
                "Albumin Distribution",
                "Albumin levels across CKD outcome groups",
                "kidney-albumin-hist"
            ),
            lg=6, className="mb-3"
        ),
        dbc.Col(
            chart_panel_diab(
                "CKD Rate by Blood Pressure Category",
                "Percentage of CKD patients in each blood pressure group",
                "kidney-bp-rate"
            ),
            lg=6, className="mb-3"
        ),
    ]),
    dbc.Row([
        dbc.Col(
            chart_panel_diab(
                "Blood Glucose vs. Serum Creatinine",
                "Relationship between two important laboratory measurements",
                "kidney-glucose-creatinine"
            ),
            lg=6, className="mb-3"
        ),
        dbc.Col(
            chart_panel_diab(
                "Clinical Features Correlation",
                "Correlation between numerical clinical measurements and CKD",
                "kidney-correlation-heatmap"
            ),
            lg=6, className="mb-3"
        ),
    ]),

])

kidney_model_tab = html.Div([
    # MODEL EVALUATION HEADER
    html.Div([
        html.H4(
            "CKD Model Performance",
            className="fw-bold mb-1"
        ),
        html.P(
            "Evaluation of Logistic Regression on unseen test data",
            className="text-muted mb-0"
        ),
    ], style={"marginBottom": "20px"}),
    # THRESHOLD FILTER
    html.Div([
        html.Label(
            "Classification Threshold",
            className="fw-bold mb-2",
            style={"color": "#0f172a"}
        ),
        dcc.Slider(
            id="kidney-threshold-slider",
            min=0.1,
            max=0.9,
            step=0.05,
            value=0.5,
            marks={
                0.1: "0.1",
                0.3: "0.3",
                0.5: "0.5",
                0.7: "0.7",
                0.9: "0.9"
            },
            tooltip={
                "placement": "bottom",
                "always_visible": False
            }
        ),
        html.Small(
            "Adjust the probability threshold to change the classification decision.",
            className="text-muted"
        )
    ], style={
        "background": "white",
        "padding": "22px",
        "borderRadius": "16px",
        "marginBottom": "20px"
    }),
    # KPI CARDS
    dbc.Row([
        dbc.Col(
            metric_card_kidney(
                "Accuracy",
                "kidney-accuracy-kpi",
                KIDNEY_ACCENT
            ),
            lg=3, sm=6, className="mb-3"
        ),
        dbc.Col(
            metric_card_kidney(
                "Precision",
                "kidney-precision-kpi",
                KIDNEY_HEALTHY
            ),
            lg=3, sm=6, className="mb-3"
        ),
        dbc.Col(
            metric_card_kidney(
                "Recall",
                "kidney-recall-kpi",
                KIDNEY_DISEASE
            ),
            lg=3, sm=6, className="mb-3"
        ),
        dbc.Col(
            metric_card_kidney(
                "F1 Score",
                "kidney-f1-kpi",
                "#f6a34d"
            ),
            lg=3, sm=6, className="mb-3"
        ),
    ]),
    # MAIN EVALUATION CHARTS
    dbc.Row([
        dbc.Col(
            chart_panel_kidney(
                "Confusion Matrix",
                "Actual vs. predicted CKD classifications",
                "kidney-confusion-heatmap"
            ),
            lg=6, className="mb-3"
        ),
        dbc.Col(
            chart_panel_kidney(
                "ROC Curve",
                f"Model discrimination performance | AUC = {auc_kidney:.3f}",
                "kidney-roc-line"
            ),
            lg=6, className="mb-3"
        ),
    ]),
    # PRECISION-RECALL & THRESHOLD ANALYSIS
    dbc.Row([
        dbc.Col(
            chart_panel_kidney(
                "Precision-Recall Curve",
                f"Precision vs. Recall | Average Precision = {average_precision_kidney:.3f}",
                "kidney-pr-curve"
            ),
            lg=6, className="mb-3"
        ),
        dbc.Col(
            chart_panel_kidney(
                "Threshold Analysis",
                "How classification metrics change with the threshold",
                "kidney-threshold-analysis"
            ),
            lg=6, className="mb-3"
        ),
    ]),
    # EVALUATION INFORMATION
    html.Div([
        html.H6(
            "Evaluation Information",
            className="fw-bold mb-2",
            style={"color": "#0f172a"}
        ),
        html.P(
            f"Test samples: {len(y_test_k):,}",
            className="mb-1",
            style={"color": "#334155"}
        ),
        html.P(
            "Model: Logistic Regression",
            className="mb-1",
            style={"color": "#334155"}
        ),
        html.P(
            "Evaluation method: Stratified train-test split",
            className="mb-0",
            style={"color": "#334155"}
        ),
    ], style={
        "background": "white",
        "color": "#0f172a",
        "padding": "20px",
        "borderRadius": "16px",
        "marginTop": "8px",
        "borderLeft": f"4px solid {KIDNEY_ACCENT}"
    }),

], style={"paddingBottom": "15px"})

kidney_full_tab = html.Div([
    dcc.Tabs(
        id="kidney-sub-tabs",
        value="kidney-explore",
        className="dashboard-tabs",
        children=[
            dcc.Tab(
                label="Explore Data",
                value="kidney-explore",
                children=explore_tab_kidney,
                className="dashboard-tab",
                selected_className="dashboard-tab--selected"
            ),
            dcc.Tab(
                label="Evaluate Model",
                value="kidney-evaluate",
                children=kidney_model_tab,
                className="dashboard-tab",
                selected_className="dashboard-tab--selected"
            ),
        ]
    )
])

# --- Main App Layout ---
app.layout = html.Div([
    dbc.Container([
        html.Div([
            html.Div("HEALTHCARE ANALYTICS / MULTI-MODEL SYSTEM", style={"fontSize": "12px", "letterSpacing": "2px", "fontWeight": "750", "color": "#bcd0ff", "marginBottom": "13px"}),
            html.H1("Unified Health Intelligence Dashboard", style={"fontWeight": "800", "fontSize": "clamp(27px, 4vw, 40px)", "margin": "0 0 8px", "color": "white"}),
            html.P("Explore multi-disease analytics, evaluate ML models, and run live risk predictions with specialist recommendations in one unified workspace.", style={"color": "#d6e1f5", "fontSize": "15px", "margin": "0 0 19px"}),
        ], style={
            "background": "linear-gradient(115deg, #101f3a 0%, #1d3976 70%, #2755a1 100%)",
            "borderRadius": "22px", "padding": "35px 35px", "color": "white",
            "boxShadow": "0 14px 35px rgba(16,31,58,0.12)", "marginBottom": "22px"
        }),
        dcc.Tabs(
            id="main-dataset-tabs", value="tab-heart", className="dashboard-tabs",
            children=[
                dcc.Tab(label="Cardiovascular Disease", value="tab-heart", children=heart_full_tab, className="dashboard-tab", selected_className="dashboard-tab--selected"),
                dcc.Tab(label="Diabetes Risk", value="tab-diabetes", children=diab_full_tab, className="dashboard-tab", selected_className="dashboard-tab--selected"),
                dcc.Tab(label="Chronic Kidney Disease", value="tab-kidney", children=kidney_full_tab, className="dashboard-tab", selected_className="dashboard-tab--selected"),
            ]
        ),
        html.P("Multi-Model Health Analytics Dashboard • Machine Learning Decision Support", style={"color": "#94a3b8", "textAlign": "center", "fontSize": "12px", "marginTop": "22px"}),
    ], style={"maxWidth": "1260px"}, fluid=True),
], style={"background": PAGE_BG, "minHeight": "100vh", "padding": "26px 12px 42px"})

# ============================================================
# 6. CALLBACK 1: UPDATE THE DATA EXPLORATION TAB
# ============================================================
# --- Dataset 1: Heart Disease ---
@app.callback(
    Output("heart-patients-kpi", "children"),
    Output("heart-disease-kpi", "children"),
    Output("heart-age-kpi", "children"),
    Output("heart-bp-kpi", "children"),
    Output("heart-cardio-pie", "figure"),
    Output("heart-age-hist", "figure"),
    Output("heart-bp-box", "figure"),
    Output("heart-cholesterol-count", "figure"),
    Output("heart-bmi-hist", "figure"),
    Output("heart-age-bp-scatter", "figure"),
    Output("heart-age-disease-rate", "figure"),
    Output("heart-bmi-violin", "figure"),
    Output("heart-correlation-heatmap", "figure"),
    Input("heart-gender-filter", "value"),
    Input("heart-age-slider", "value"),
)

def update_overview_heart(selected_gender, age_range):
    filtered = df_heart[
        (df_heart["age_years"] >= age_range[0]) &
        (df_heart["age_years"] <= age_range[1])
    ].copy()
    if selected_gender != "All":
        filtered = filtered[
            filtered["gender"] == int(selected_gender)
        ]
    if filtered.empty:
        empty_figs = []
        for _ in range(9):
            fig = px.scatter()
            fig.add_annotation(
                text="No patients match these filters",
                showarrow=False,
                font={"size": 14}
            )
            fig.update_xaxes(visible=False)
            fig.update_yaxes(visible=False)
            empty_figs.append(format_chart_heart(fig))
        return (
            "0",
            "—",
            "—",
            "—",
            *empty_figs
        )
    patients = f"{len(filtered):,}"
    disease_rate = f"{filtered['cardio'].mean():.1%}"
    avg_age = f"{filtered['age_years'].mean():.1f} years"
    avg_bp = f"{filtered['ap_hi'].mean():.1f} mmHg"
    filtered["cardio_txt"] = filtered["cardio"].map({
        0: "No Disease",
        1: "Cardiovascular Disease"
    })
    pie_fig = px.pie(
        filtered,
        names="cardio_txt",
        hole=0.62,
        color="cardio_txt",
        color_discrete_map={
            "No Disease": TEAL,
            "Cardiovascular Disease": RED
        }
    )

    pie_fig.update_traces(
        textinfo="percent+label",
        textposition="outside",
        textfont={"color": WHITE, "size": 12, "family": "IBM Plex Sans, Arial, sans-serif"},
        outsidetextfont={"color": WHITE, "size": 12, "family": "IBM Plex Sans, Arial, sans-serif"},
        automargin=True,
        marker={"line": {"color": "white", "width": 2}},
    )
    pie_fig.update_layout(showlegend=False)
    age_fig = px.histogram(
        filtered,
        x="age_years",
        nbins=25,
        color_discrete_sequence=[BLUE],
        labels={"age_years": "Age (years)"}
    )
    age_fig.update_yaxes(title="Number of patients")
    bp_fig = px.box(
        filtered,
        x="cardio",
        y="ap_hi",
        color="cardio",
        color_discrete_map={
            0: TEAL,
            1: RED
        },
        points="outliers",
        labels={
            "cardio": "Disease Status",
            "ap_hi": "Systolic Blood Pressure (mmHg)"
        }
    )
    bp_fig.update_xaxes(
        tickmode="array",
        tickvals=[0, 1],
        ticktext=["No Disease", "Disease"]
    )
    cholesterol_data = (
        filtered.groupby(["cholesterol", "cardio"])
        .size()
        .reset_index(name="Patients")
    )
    cholesterol_data["Cholesterol Category"] = (
        cholesterol_data["cholesterol"].map({
            1: "Normal",
            2: "Above Normal",
            3: "Well Above Normal"
        })
    )
    cholesterol_fig = px.bar(
        cholesterol_data,
        x="Cholesterol Category",
        y="Patients",
        color="cardio",
        barmode="group",
        color_discrete_map={
            0: TEAL,
            1: RED
        },
        category_orders={
            "Cholesterol Category": [
                "Normal",
                "Above Normal",
                "Well Above Normal"
            ]
        },
        labels={
            "cardio": "Disease Status",
            "Patients": "Number of patients"
        }
    )
    bmi_fig = px.histogram(
        filtered,
        x="bmi",
        nbins=25,
        color="cardio",
        color_discrete_map={
            0: TEAL,
            1: RED
        },
        barmode="overlay",
        opacity=0.60,
        labels={
            "bmi": "Body Mass Index (BMI)",
            "cardio": "Disease Status"
        }
    )
    bmi_fig.update_yaxes(title="Number of patients")
    scatter_fig = px.scatter(
        filtered,
        x="age_years",
        y="ap_hi",
        color="cardio",
        color_discrete_map={
            0: TEAL,
            1: RED
        },
        opacity=0.55,
        labels={
            "age_years": "Age (years)",
            "ap_hi": "Systolic Blood Pressure (mmHg)",
            "cardio": "Disease Status"
        }
    )
    age_data = filtered.copy()
    age_data["Age Group"] = pd.cut(
        age_data["age_years"],
        bins=[0, 40, 50, 60, 70, 200],
        labels=[
            "Under 40",
            "40–49",
            "50–59",
            "60–69",
            "70+"
        ],
        right=False
    )
    age_rate = (
        age_data.groupby("Age Group", observed=True)["cardio"]
        .mean()
        .reset_index()
    )
    age_rate["Disease Rate (%)"] = age_rate["cardio"] * 100
    age_rate_fig = px.bar(
        age_rate,
        x="Age Group",
        y="Disease Rate (%)",
        color="Disease Rate (%)",
        color_continuous_scale=["#93c5fd", BLUE],
        text="Disease Rate (%)",
        labels={
            "Age Group": "Age Group",
            "Disease Rate (%)": "Disease Rate"
        }
    )
    age_rate_fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside"
    )
    age_rate_fig.update_yaxes(
        title="Disease Rate (%)",
        range=[0, 100]
    )
    age_rate_fig.update_layout(coloraxis_showscale=False)
    bmi_violin_fig = px.violin(
        filtered,
        x="cardio",
        y="bmi",
        color="cardio",
        box=True,
        points=False,
        color_discrete_map={
            0: TEAL,
            1: RED
        },
        labels={
            "cardio": "Disease Status",
            "bmi": "Body Mass Index (BMI)"
        }
    )
    bmi_violin_fig.update_xaxes(
        tickmode="array",
        tickvals=[0, 1],
        ticktext=["No Disease", "Disease"]
    )
    numeric_data = filtered.select_dtypes(include="number").copy()
    if "id" in numeric_data.columns:
        numeric_data = numeric_data.drop(columns=["id"])

    correlation = numeric_data.corr()

    correlation_fig = px.imshow(
        correlation,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        labels={
            "x": "Health Indicators",
            "y": "Health Indicators",
            "color": "Correlation"
        }
    )
    correlation_fig.update_traces(
        hovertemplate=(
            "%{y} vs %{x}<br>"
            "Correlation: %{z:.2f}"
            "<extra></extra>"
        )
    )
    correlation_fig.update_layout(
        xaxis={"tickangle": -35}
    )
    return (
        patients,
        disease_rate,
        avg_age,
        avg_bp,
        format_chart_heart(pie_fig),
        format_chart_heart(age_fig),
        format_chart_heart(bp_fig),
        format_chart_heart(cholesterol_fig),
        format_chart_heart(bmi_fig),
        format_chart_heart(scatter_fig),
        format_chart_heart(age_rate_fig),
        format_chart_heart(bmi_violin_fig),
        format_chart_heart(correlation_fig),
    )

# --- Dataset 2: Diabetes ---
@app.callback(
    Output("diab-patients-kpi", "children"),
    Output("diab-rate-kpi", "children"),
    Output("diab-hba1c-kpi", "children"),
    Output("diab-glucose-kpi", "children"),
    Output("diab-class-pie", "figure"),
    Output("diab-hba1c-hist", "figure"),
    Output("diab-glucose-scatter", "figure"),
    Output("diab-breakdown-bar", "figure"),
    Output("diab-bmi-violin", "figure"),
    Output("diab-risk-score-box", "figure"),
    Output("diab-smoking-rate", "figure"),
    Output("diab-comorbidity-rate", "figure"),
    Output("diab-correlation-heatmap", "figure"),
    Input("diab-gender-filter", "value"),
    Input("diab-age-filter", "value"),
    Input("diab-bmi-filter", "value"),
    Input("diab-breakdown-select", "value"),
)

def update_explore_diab(gender, age_group, bmi_category, breakdown):
    filtered = df.copy()
    if gender != "All":
        filtered = filtered[filtered["gender"] == gender]
    if age_group != "All":
        filtered = filtered[filtered["age_group"] == age_group]
    if bmi_category != "All":
        filtered = filtered[filtered["bmi_category"] == bmi_category]
    if filtered.empty:
        blank_figures = []
        for _ in range(9):
            blank_figures.append(empty_figure_diab())
        return (
            "0",
            "-",
            "-",
            "-",
            *blank_figures
        )
    patients = f"{len(filtered):,}"
    rate = f"{filtered['diabetes'].mean():.1%}"
    hba1c = f"{filtered['HbA1c_level'].mean():.2f}"
    glucose = f"{filtered['blood_glucose_level'].mean():.0f}"
    pie_fig = px.pie(
        filtered,
        names="result",
        hole=0.62,
        color="result",
        color_discrete_map=RESULT_COLORS_DIAB,
        category_orders={
            "result": ["No diabetes", "Diabetes"]
        }
    )
    pie_fig.update_traces(
        textinfo="percent+label",
        textposition="outside",
        marker={"line": {"color": "white", "width": 2}}
    )
    pie_fig.update_layout(showlegend=False)
    hist_fig = px.histogram(
        filtered,
        x="HbA1c_level",
        color="result",
        nbins=30,
        barmode="overlay",
        histnorm="percent",
        opacity=0.75,
        color_discrete_map=RESULT_COLORS_DIAB,
        category_orders={
            "result": ["No diabetes", "Diabetes"]
        },
        labels={
            "HbA1c_level": "HbA1c Level (%)",
            "result": "Diabetes Status"
        }
    )
    hist_fig.update_yaxes(title="Percent of group")
    sample = filtered.sample(
        n=min(len(filtered), 3000),
        random_state=1
    ).sort_values("diabetes")
    scatter_fig = px.scatter(
        sample,
        x="HbA1c_level",
        y="blood_glucose_level",
        color="result",
        color_discrete_map=RESULT_COLORS_DIAB,
        opacity=0.55,
        hover_data=["age", "bmi", "risk_score"],
        labels={
            "HbA1c_level": "HbA1c Level (%)",
            "blood_glucose_level": "Blood Glucose (mg/dL)",
            "result": "Diabetes Status"
        }
    )
    groups = (
        filtered.groupby(breakdown, observed=True)["diabetes"]
        .agg(rate="mean", patients="size")
        .reindex(ORDERS[breakdown])
        .dropna()
        .reset_index()
    )
    groups["rate"] = groups["rate"] * 100
    bar_fig = px.bar(
        groups,
        x=breakdown,
        y="rate",
        text=groups["rate"].map("{:.1f}%".format),
        hover_data={
            "patients": True,
            "rate": ":.1f"
        },
        color="rate",
        color_continuous_scale=[
            [0, "#f5cdbd"],
            [1, DIABETIC]
        ],
        labels={
            breakdown: BREAKDOWNS[breakdown],
            "rate": "Diabetes Rate (%)"
        }
    )
    bar_fig.update_traces(
        textposition="outside",
        cliponaxis=False
    )
    bar_fig.update_layout(coloraxis_showscale=False)
    bar_fig.add_hline(
        y=OVERALL_RATE * 100,
        line_dash="dash",
        line_color=INK,
        annotation_text="Overall rate",
        annotation_position="top left",
        annotation_font_color=MUTED_DIAB
    )
    bar_fig.update_yaxes(
        title="Diabetes Rate (%)",
        rangemode="tozero"
    )
    bmi_fig = px.violin(
        filtered,
        x="result",
        y="bmi",
        color="result",
        box=True,
        points=False,
        color_discrete_map=RESULT_COLORS_DIAB,
        category_orders={
            "result": ["No diabetes", "Diabetes"]
        },
        labels={
            "result": "Diabetes Status",
            "bmi": "Body Mass Index (BMI)"
        }
    )
    risk_fig = px.box(
        filtered,
        x="result",
        y="risk_score",
        color="result",
        points="outliers",
        color_discrete_map=RESULT_COLORS_DIAB,
        category_orders={
            "result": ["No diabetes", "Diabetes"]
        },
        labels={
            "result": "Diabetes Status",
            "risk_score": "Risk Score"
        }
    )
    smoking_data = (
        filtered.groupby("smoking_history", observed=True)["diabetes"]
        .agg(rate="mean", patients="size")
        .reset_index()
    )
    smoking_data["rate_pct"] = smoking_data["rate"] * 100
    smoking_fig = px.bar(
        smoking_data,
        x="smoking_history",
        y="rate_pct",
        color="rate_pct",
        text=smoking_data["rate_pct"].map("{:.1f}%".format),
        hover_data={"patients": True},
        color_continuous_scale=[
            [0, "#f5cdbd"],
            [1, DIABETIC]
        ],
        labels={
            "smoking_history": "Smoking History",
            "rate_pct": "Diabetes Rate (%)"
        }
    )
    smoking_fig.update_traces(
        textposition="outside",
        cliponaxis=False
    )
    smoking_fig.update_layout(coloraxis_showscale=False)
    smoking_fig.update_yaxes(
        title="Diabetes Rate (%)",
        rangemode="tozero"
    )
    comorbidity_data = filtered.copy()
    comorbidity_data["comorbidity_group"] = "Neither condition"
    comorbidity_data.loc[
        (comorbidity_data["hypertension"] == 1) &
        (comorbidity_data["heart_disease"] == 0),
        "comorbidity_group"
    ] = "Hypertension only"
    comorbidity_data.loc[
        (comorbidity_data["hypertension"] == 0) &
        (comorbidity_data["heart_disease"] == 1),
        "comorbidity_group"
    ] = "Heart disease only"
    comorbidity_data.loc[
        (comorbidity_data["hypertension"] == 1) &
        (comorbidity_data["heart_disease"] == 1),
        "comorbidity_group"
    ] = "Both conditions"
    comorbidity_summary = (
        comorbidity_data.groupby("comorbidity_group")["diabetes"]
        .agg(rate="mean", patients="size")
        .reset_index()
    )
    comorbidity_summary["rate_pct"] = (
        comorbidity_summary["rate"] * 100
    )
    comorbidity_order = [
        "Neither condition",
        "Hypertension only",
        "Heart disease only",
        "Both conditions"
    ]
    comorbidity_fig = px.bar(
        comorbidity_summary,
        x="comorbidity_group",
        y="rate_pct",
        color="rate_pct",
        text=comorbidity_summary["rate_pct"].map("{:.1f}%".format),
        hover_data={"patients": True},
        category_orders={
            "comorbidity_group": comorbidity_order
        },
        color_continuous_scale=[
            [0, "#f5cdbd"],
            [1, DIABETIC]
        ],
        labels={
            "comorbidity_group": "Health Conditions",
            "rate_pct": "Diabetes Rate (%)"
        }
    )
    comorbidity_fig.update_traces(
        textposition="outside",
        cliponaxis=False
    )
    comorbidity_fig.update_layout(coloraxis_showscale=False)
    comorbidity_fig.update_xaxes(tickangle=-15)
    comorbidity_fig.update_yaxes(
        title="Diabetes Rate (%)",
        rangemode="tozero"
    )
    correlation_columns = [
        "age",
        "hypertension",
        "heart_disease",
        "bmi",
        "HbA1c_level",
        "blood_glucose_level",
        "diabetes",
        "risk_score"
    ]
    available_columns = [
        col for col in correlation_columns
        if col in filtered.columns
    ]
    correlation = filtered[available_columns].corr()
    correlation_fig = px.imshow(
        correlation,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        labels={
            "x": "Health Indicators",
            "y": "Health Indicators",
            "color": "Correlation"
        }
    )
    correlation_fig.update_layout(
        xaxis={"tickangle": -35}
    )
    return (
        patients,
        rate,
        hba1c,
        glucose,
        format_chart_diab(pie_fig),
        format_chart_diab(hist_fig),
        format_chart_diab(scatter_fig),
        format_chart_diab(bar_fig),
        format_chart_diab(bmi_fig),
        format_chart_diab(risk_fig),
        format_chart_diab(smoking_fig),
        format_chart_diab(comorbidity_fig),
        format_chart_diab(correlation_fig)
    )

# --- Dataset 3: Chronic Kidney Disease ---
@app.callback(
    Output("kidney-patients-kpi", "children"),
    Output("kidney-rate-kpi", "children"),
    Output("kidney-age-kpi", "children"),
    Output("kidney-creatinine-kpi", "children"),
    Output("kidney-class-pie", "figure"),
    Output("kidney-age-hist", "figure"),
    Output("kidney-age-creatinine-scatter", "figure"),
    Output("kidney-age-group-count", "figure"),
    Output("kidney-urea-box", "figure"),
    Output("kidney-hemoglobin-box", "figure"),
    Output("kidney-albumin-hist", "figure"),
    Output("kidney-bp-rate", "figure"),
    Output("kidney-glucose-creatinine", "figure"),
    Output("kidney-correlation-heatmap", "figure"),
    Input("kidney-age-filter", "value"),
    Input("kidney-age-slider", "value"),
)
def update_kidney_overview(selected_age_group, min_age):
    filtered = df_kidney[
        df_kidney["Age"] >= min_age
    ].copy()

    if selected_age_group != "All":
        filtered = filtered[
            filtered["Age_Group"] == selected_age_group
        ]
    if filtered.empty:
        empty_fig = format_chart_diab(
            px.scatter(
                title="No data available for the selected filters"
            )
        )
        return (
            "0", "N/A", "N/A", "N/A",
            *([empty_fig] * 10)
        )
    patients = f"{len(filtered):,}"
    ckd_rate = (
        filtered["Chronic_Kidney_Disease"]
        .eq("si")
        .mean()
    )
    ckd_rate = f"{ckd_rate:.1%}"
    average_age = f"{filtered['Age'].mean():.1f} years"
    average_creatinine = (
        f"{filtered['Serum_Creatinine'].mean():.2f}"
    )
    filtered["CKD_Result"] = (
        filtered["Chronic_Kidney_Disease"]
        .map({
            "no": "No CKD",
            "si": "CKD"
        })
    )
    COLORS = {
        "No CKD": HEALTHY,
        "CKD": DIABETIC
    }
    ORDER = ["No CKD", "CKD"]
    pie_fig = px.pie(
        filtered,
        names="CKD_Result",
        hole=0.58,
        color="CKD_Result",
        color_discrete_map=COLORS,
        category_orders={
            "CKD_Result": ORDER
        },
    )
    pie_fig.update_traces(
        textinfo="percent+label",
        textposition="outside",
        textfont={
            "color": "#F8FAFC",
            "size": 13,
        },
        marker={
            "line": {
                "color": "white",
                "width": 2,
            }
        },
    )
    pie_fig.update_layout(showlegend=False)
    pie_fig.update_layout(showlegend=False)
    hist_fig = px.histogram(
        filtered,
        x="Age",
        nbins=20,
        color="CKD_Result",
        barmode="overlay",
        opacity=0.75,
        color_discrete_map=COLORS,
        category_orders={
            "CKD_Result": ORDER
        },
        labels={
            "Age": "Age (years)",
            "CKD_Result": "CKD Outcome"
        },
    )
    hist_fig.update_yaxes(title="Number of patients")
    scatter_fig = px.scatter(
        filtered,
        x="Age",
        y="Serum_Creatinine",
        color="CKD_Result",
        color_discrete_map=COLORS,
        category_orders={
            "CKD_Result": ORDER
        },
        opacity=0.7,
        hover_data=[
            "Blood_Urea",
            "Hemoglobin",
            "Blood_Pressure"
        ],
        labels={
            "Age": "Age (years)",
            "Serum_Creatinine": "Serum Creatinine",
            "CKD_Result": "CKD Outcome"
        },
    )
    count_fig = px.histogram(
        filtered,
        x="Age_Group",
        color="CKD_Result",
        barmode="group",
        color_discrete_map=COLORS,
        category_orders={
            "Age_Group": [
                "child",
                "young_adult",
                "middle_aged",
                "senior"
            ],
            "CKD_Result": ORDER
        },
        labels={
            "Age_Group": "Age Group",
            "CKD_Result": "CKD Outcome"
        },
    )
    count_fig.update_yaxes(title="Number of patients")
    count_fig.update_xaxes(tickangle=-15)
    urea_fig = px.box(
        filtered,
        x="CKD_Result",
        y="Blood_Urea",
        color="CKD_Result",
        color_discrete_map=COLORS,
        category_orders={
            "CKD_Result": ORDER
        },
        points="outliers",
        labels={
            "CKD_Result": "CKD Outcome",
            "Blood_Urea": "Blood Urea"
        },
    )
    urea_fig.update_layout(showlegend=False)
    urea_fig.update_yaxes(title="Blood Urea")
    hemoglobin_fig = px.violin(
        filtered,
        x="CKD_Result",
        y="Hemoglobin",
        color="CKD_Result",
        color_discrete_map=COLORS,
        category_orders={
            "CKD_Result": ORDER
        },
        box=True,
        points=False,
        labels={
            "CKD_Result": "CKD Outcome",
            "Hemoglobin": "Hemoglobin"
        },
    )
    hemoglobin_fig.update_layout(showlegend=False)
    hemoglobin_fig.update_yaxes(title="Hemoglobin")
    albumin_fig = px.histogram(
        filtered,
        x="Albumin",
        color="CKD_Result",
        barmode="group",
        color_discrete_map=COLORS,
        category_orders={
            "CKD_Result": ORDER
        },
        labels={
            "Albumin": "Albumin Level",
            "CKD_Result": "CKD Outcome"
        },
    )

    albumin_fig.update_yaxes(title="Number of patients")
    bp_groups = (
        filtered.groupby(
            "Blood_Pressure_Category",
            observed=True
        )["Chronic_Kidney_Disease"]
        .apply(lambda x: x.eq("si").mean() * 100)
        .reset_index(name="CKD_Rate")
    )

    bp_fig = px.bar(
        bp_groups,
        x="Blood_Pressure_Category",
        y="CKD_Rate",
        text=bp_groups["CKD_Rate"].map(
            "{:.1f}%".format
        ),
        color="CKD_Rate",
        color_continuous_scale=[
            [0, "#b9d8e8"],
            [1, DIABETIC]
        ],
        labels={
            "Blood_Pressure_Category": "Blood Pressure Category",
            "CKD_Rate": "CKD Rate (%)"
        },
    )
    bp_fig.update_traces(
        textposition="outside",
        cliponaxis=False
    )
    bp_fig.update_layout(
        coloraxis_showscale=False
    )
    bp_fig.update_yaxes(
        title="CKD Rate (%)",
        rangemode="tozero"
    )
    glucose_fig = px.scatter(
        filtered,
        x="Blood_Glucose_Random",
        y="Serum_Creatinine",
        color="CKD_Result",
        color_discrete_map=COLORS,
        category_orders={
            "CKD_Result": ORDER
        },
        opacity=0.7,
        hover_data=[
            "Age",
            "Blood_Urea",
            "Blood_Pressure"
        ],
        labels={
            "Blood_Glucose_Random": "Random Blood Glucose",
            "Serum_Creatinine": "Serum Creatinine",
            "CKD_Result": "CKD Outcome"
        },
    )
    correlation_columns = [
        "Age",
        "Blood_Pressure",
        "Specific_Gravity",
        "Albumin",
        "Sugar",
        "Blood_Glucose_Random",
        "Blood_Urea",
        "Serum_Creatinine",
        "Sodium",
        "Potassium",
        "Hemoglobin",
        "Packed_Cell_Volume",
        "White_Blood_Cell_Count",
        "Red_Blood_Cell_Count"
    ]
    correlation_data = filtered[
        correlation_columns
    ].copy()
    correlation_data["CKD_Encoded"] = (
        filtered["Chronic_Kidney_Disease"]
        .eq("si")
        .astype(int)
    )
    correlation_matrix = correlation_data.corr()
    correlation_fig = px.imshow(
        correlation_matrix,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        labels={
            "x": "Clinical Features",
            "y": "Clinical Features",
            "color": "Correlation"
        },
    )
    correlation_fig.update_layout(
        coloraxis_colorbar={
            "title": "Correlation"
        }
    )
    pie_styled = format_chart_diab(pie_fig)
    for trace in pie_styled.data:
        if trace.type == "pie":
            trace.textposition = "outside"
            trace.textinfo = "percent+label"
            trace.textfont = {"color": "#F8FAFC", "size": 13}
            if hasattr(trace, "outsidetextfont"):
                trace.outsidetextfont = {"color": "#F8FAFC", "size": 13}
    return (
        patients,
        ckd_rate,
        average_age,
        average_creatinine,

        format_chart_diab(pie_styled),
        format_chart_diab(hist_fig),
        format_chart_diab(scatter_fig),
        format_chart_diab(count_fig),
        format_chart_diab(urea_fig),
        format_chart_diab(hemoglobin_fig),
        format_chart_diab(albumin_fig),
        format_chart_diab(bp_fig),
        format_chart_diab(glucose_fig),
        format_chart_diab(correlation_fig),
    )

# ============================================================
# 7. CALLBACK 2: UPDATE THE MODEL EVALUATION TAB
# ============================================================
# --- Dataset 1: Heart Disease ---
@app.callback(
    Output("heart-accuracy-kpi", "children"),
    Output("heart-precision-kpi", "children"),
    Output("heart-recall-kpi", "children"),
    Output("heart-f1-kpi", "children"),
    Output("heart-confusion-heatmap", "figure"),
    Output("heart-roc-line", "figure"),
    Output("heart-prob-hist", "figure"),
    Output("heart-pr-curve", "figure"),
    Output("heart-threshold-analysis", "figure"),
    Output("heart-feature-importance", "figure"),
    Input("heart-threshold-slider", "value"),
)
def update_model_heart(threshold):

    predictions = (
        heart_full_prob >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_test_full, predictions
    )

    precision = precision_score(
        y_test_full, predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test_full, predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test_full, predictions,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test_full,
        predictions,
        labels=[0, 1]
    )

    confusion_fig = px.imshow(
        matrix,
        x=["No Disease", "Disease"],
        y=["No Disease", "Disease"],
        text_auto=True,
        aspect="auto",
        color_continuous_scale="Blues",
        labels={
            "x": "Predicted Class",
            "y": "Actual Class",
            "color": "Number of Patients"
        },
    )

    confusion_fig.update_traces(textfont={"size": 22})
    confusion_fig.update_layout(coloraxis_showscale=False)

    # ROC Curve
    roc_fig = px.line(
        x=fpr_heart_full,
        y=tpr_heart_full,
        labels={
            "x": "False Positive Rate",
            "y": "True Positive Rate"
        },
    )

    roc_fig.update_traces(
        line={"color": BLUE, "width": 3},
        name=f"ROC-AUC = {auc_heart_full:.3f}"
    )

    roc_fig.add_scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Random Baseline",
        line={"color": "#b3c0d1", "dash": "dash"}
    )

    roc_fig.update_xaxes(range=[0, 1])
    roc_fig.update_yaxes(range=[0, 1.03])

    # Predicted Probability Distribution
    test_df = pd.DataFrame({
        "Predicted Probability": heart_full_prob,
        "Actual Outcome": y_test_full.map({
            0: "No Cardiovascular Disease",
            1: "Cardiovascular Disease"
        }).to_numpy(),
    })

    prob_fig = px.histogram(
        test_df,
        x="Predicted Probability",
        color="Actual Outcome",
        barmode="overlay",
        opacity=0.70,
        nbins=25,
        color_discrete_map=RESULT_COLORS_HEART,
    )

    prob_fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color=DARK,
        annotation_text=f"Threshold = {threshold:.2f}",
        annotation_position="top"
    )

    threshold_fig = px.line(
        threshold_df_h,
        x="Threshold",
        y=["Precision", "Recall", "F1 Score"],
        labels={
            "Threshold": "Classification Threshold",
            "value": "Score",
            "variable": "Metric"
        },
        color_discrete_map={
            "Precision": BLUE,
            "Recall": TEAL,
            "F1 Score": "#f6a34d"
        }
    )

    threshold_fig.update_layout(
        title="Performance Metrics Across Thresholds",
        yaxis_range=[0, 1.03]
    )

    threshold_fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color=RED,
        annotation_text=f"Selected Threshold = {threshold:.2f}"
    )

    return (
        f"{accuracy:.1%}",
        f"{precision:.1%}",
        f"{recall:.1%}",
        f"{f1:.1%}",
        format_chart_heart(confusion_fig),
        format_chart_heart(roc_fig),
        format_chart_heart(prob_fig),
        format_chart_heart(pr_fig_heart),
        format_chart_heart(threshold_fig),
        format_chart_heart(feature_importance_fig_h),
    )

# --- Dataset 2: Diabetes ---
@app.callback(
    Output("diab-accuracy-kpi", "children"),
    Output("diab-precision-kpi", "children"),
    Output("diab-recall-kpi", "children"),
    Output("diab-f1-kpi", "children"),
    Output("diab-auc-kpi", "children"),
    Output("diab-specificity-kpi", "children"),
    Output("diab-confusion-heatmap", "figure"),
    Output("diab-roc-line", "figure"),
    Output("diab-pr-curve", "figure"),
    Output("diab-prob-hist", "figure"),
    Output("diab-importance-bar", "figure"),
    Output("diab-calibration-curve", "figure"),
    Output("diab-classification-report", "figure"),
    Output("diab-error-analysis", "figure"),
    Input("diab-threshold-slider", "value"),
)
def update_model_diab(threshold):
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix,
        roc_curve,
        roc_auc_score,
        precision_recall_curve,
        average_precision_score,
        classification_report,
    )
    from sklearn.calibration import calibration_curve

    # 1. LOAD SAVED TEST PREDICTIONS
    y_true = diabetes_predictions_df["Actual"].astype(int).to_numpy()
    probabilities = (
        diabetes_predictions_df["Probability_Diabetes"]
        .astype(float)
        .to_numpy()
    )
    predictions = (probabilities >= threshold).astype(int)

    # 2. CALCULATE PERFORMANCE METRICS
    accuracy = accuracy_score(y_true, predictions)
    precision = precision_score(y_true, predictions, zero_division=0)
    recall = recall_score(y_true, predictions, zero_division=0)
    f1 = f1_score(y_true, predictions, zero_division=0)
    auc_value = roc_auc_score(y_true, probabilities)
    average_precision = average_precision_score(y_true, probabilities)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0

    # 3. CONFUSION MATRIX
    labels = ["No diabetes", "Diabetes"]
    confusion_fig = px.imshow(
        matrix,
        x=labels,
        y=labels,
        text_auto=",",
        aspect="auto",
        color_continuous_scale=[
            [0, "#eef5f6"],
            [1, ACCENT],
        ],
        labels={
            "x": "Predicted",
            "y": "Actual",
            "color": "Patients",
        },
    )
    confusion_fig.update_traces(textfont={"size": 20})
    confusion_fig.update_layout(coloraxis_showscale=False)

    # 4. ROC CURVE
    fpr, tpr, _ = roc_curve(y_true, probabilities)
    point_fpr = fp / (fp + tn) if (fp + tn) else 0
    point_tpr = tp / (tp + fn) if (tp + fn) else 0
    roc_fig = px.line(
        x=fpr,
        y=tpr,
        labels={
            "x": "False positive rate",
            "y": "True positive rate",
        },
    )
    roc_fig.update_traces(
        line={"color": ACCENT, "width": 3},
        name=f"ROC-AUC {auc_value:.3f}",
        showlegend=True,
    )
    roc_fig.add_scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Random guess",
        line={"color": "#b3c0c7", "dash": "dash"},
    )
    roc_fig.add_scatter(
        x=[point_fpr],
        y=[point_tpr],
        mode="markers",
        name=f"Threshold {threshold:.2f}",
        marker={"color": DIABETIC, "size": 12},
    )
    roc_fig.update_xaxes(range=[0, 1])
    roc_fig.update_yaxes(range=[0, 1.03])

    # 5. PRECISION-RECALL CURVE
    pr_precision, pr_recall, _ = precision_recall_curve(
        y_true, probabilities
    )
    pr_fig = px.line(
        x=pr_recall,
        y=pr_precision,
        labels={
            "x": "Recall",
            "y": "Precision",
        },
    )
    pr_fig.update_traces(
        line={"color": ACCENT, "width": 3},
        name=f"PR-AUC {average_precision:.3f}",
        showlegend=True,
    )
    pr_fig.add_scatter(
        x=[recall],
        y=[precision],
        mode="markers",
        name=f"Threshold {threshold:.2f}",
        marker={"color": DIABETIC, "size": 12},
    )
    pr_fig.update_xaxes(range=[0, 1])
    pr_fig.update_yaxes(range=[0, 1.03])

    # 6. PREDICTED PROBABILITY DISTRIBUTION
    test_df_diab = pd.DataFrame({
        "Predicted probability": probabilities,
        "Actual outcome": pd.Series(y_true).map({
            0: "No diabetes",
            1: "Diabetes",
        }),
    })
    prob_fig = px.histogram(
        test_df_diab,
        x="Predicted probability",
        color="Actual outcome",
        barmode="overlay",
        histnorm="percent",
        opacity=0.75,
        nbins=25,
        color_discrete_map=RESULT_COLORS_DIAB,
        category_orders={
            "Actual outcome": ["No diabetes", "Diabetes"]
        },
    )
    prob_fig.update_yaxes(title="Percent of group")
    prob_fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color=INK,
        annotation_text=f"Threshold {threshold:.2f}",
        annotation_position="top",
    )

    # 7. FEATURE IMPORTANCE
    importance_df = diabetes_feature_importance_df.copy()
    importance_df = importance_df.sort_values(
        "importance", ascending=True
    ).tail(15)
    importance_df["Feature"] = (
        importance_df["feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
        .str.replace("_", " ", regex=False)
    )
    importance_fig = px.bar(
        importance_df,
        x="importance",
        y="Feature",
        orientation="h",
        color_discrete_sequence=[ACCENT],
        labels={
            "importance": "Importance",
            "Feature": "",
        },
    )
    importance_fig.update_layout(
        yaxis={"categoryorder": "total ascending"}
    )

    # 8. CALIBRATION CURVE
    fraction_positive, mean_predicted = calibration_curve(
        y_true,
        probabilities,
        n_bins=10,
        strategy="quantile",
    )
    calibration_fig = px.line(
        x=mean_predicted,
        y=fraction_positive,
        markers=True,
        labels={
            "x": "Mean predicted probability",
            "y": "Fraction of positives",
        },
    )
    calibration_fig.update_traces(
        line={"color": ACCENT, "width": 3},
        marker={"size": 8},
        name="Gradient Boosting",
    )
    calibration_fig.add_scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Perfect calibration",
        line={"color": "#b3c0c7", "dash": "dash"},
    )
    calibration_fig.update_xaxes(range=[0, 1])
    calibration_fig.update_yaxes(range=[0, 1])

    # 9. CLASSIFICATION REPORT
    report = classification_report(
        y_true,
        predictions,
        labels=[0, 1],
        target_names=["No diabetes", "Diabetes"],
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report).T.loc[
        ["No diabetes", "Diabetes", "macro avg", "weighted avg"],
        ["precision", "recall", "f1-score"],
    ]
    report_fig = px.imshow(
        report_df,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale=[
            [0, "#eef5f6"],
            [1, ACCENT],
        ],
        labels={
            "x": "Metric",
            "y": "Class",
            "color": "Score",
        },
        zmin=0,
        zmax=1,
    )
    report_fig.update_traces(textfont={"size": 14})
    report_fig.update_layout(coloraxis_showscale=False)

    # 10. ERROR ANALYSIS
    error_df = pd.DataFrame({
        "Prediction outcome": [
            "True Negative",
            "False Positive",
            "False Negative",
            "True Positive",
        ],
        "Patients": [tn, fp, fn, tp],
        "Type": [
            "Correct",
            "Incorrect",
            "Incorrect",
            "Correct",
        ],
    })
    error_fig = px.bar(
        error_df,
        x="Prediction outcome",
        y="Patients",
        color="Type",
        text="Patients",
        color_discrete_map={
            "Correct": HEALTHY,
            "Incorrect": DIABETIC,
        },
    )
    error_fig.update_traces(textposition="outside")

    # 11. RETURN ALL KPIs AND FIGURES
    return (
        f"{accuracy:.1%}",
        f"{precision:.1%}",
        f"{recall:.1%}",
        f"{f1:.1%}",
        f"{auc_value:.3f}",
        f"{specificity:.1%}",
        format_chart_diab(confusion_fig),
        format_chart_diab(roc_fig),
        format_chart_diab(pr_fig),
        format_chart_diab(prob_fig),
        format_chart_diab(importance_fig),
        format_chart_diab(calibration_fig),
        format_chart_diab(report_fig),
        format_chart_diab(error_fig),
    )

# --- Dataset 3: Chronic Kidney Disease ---
@app.callback(
    Output("kidney-accuracy-kpi", "children"),
    Output("kidney-precision-kpi", "children"),
    Output("kidney-recall-kpi", "children"),
    Output("kidney-f1-kpi", "children"),
    Output("kidney-confusion-heatmap", "figure"),
    Output("kidney-roc-line", "figure"),
    Output("kidney-pr-curve", "figure"),
    Output("kidney-threshold-analysis", "figure"),
    Input("kidney-threshold-slider", "value"),
)
def update_model_kidney(threshold):

    # Predictions based on the selected threshold.
    predictions = (
        test_probability_kidney >= threshold
    ).astype(int)

    # Evaluation metrics.
    accuracy = accuracy_score(y_test_k, predictions)

    precision = precision_score(
        y_test_k,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test_k,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test_k,
        predictions,
        zero_division=0
    )

    # Confusion Matrix.
    labels = ["No CKD", "CKD"]

    matrix = confusion_matrix(
        y_test_k,
        predictions,
        labels=[0, 1]
    )

    confusion_fig = px.imshow(
        matrix,
        x=labels,
        y=labels,
        text_auto=True,
        aspect="auto",
        color_continuous_scale=[
            [0, "#eef5f6"],
            [1, KIDNEY_ACCENT]
        ],
        labels={
            "x": "Predicted",
            "y": "Actual",
            "color": "Patients"
        },
    )

    confusion_fig.update_traces(
        textfont={"size": 20}
    )

    confusion_fig.update_layout(
        coloraxis_showscale=False
    )

    # Calculate the operating point for the selected threshold.
    tn, fp, fn, tp = matrix.ravel()

    point_fpr = fp / (fp + tn) if (fp + tn) else 0
    point_tpr = tp / (tp + fn) if (tp + fn) else 0

    # ROC Curve.
    roc_fig = px.line(
        x=fpr_k,
        y=tpr_k,
        labels={
            "x": "False Positive Rate",
            "y": "True Positive Rate"
        }
    )

    roc_fig.update_traces(
        line={
            "color": KIDNEY_ACCENT,
            "width": 3
        },
        name=f"ROC-AUC {auc_kidney:.3f}",
        showlegend=True
    )

    roc_fig.add_scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Random Guess",
        line={
            "color": "#b3c0c7",
            "dash": "dash"
        }
    )

    roc_fig.add_scatter(
        x=[point_fpr],
        y=[point_tpr],
        mode="markers",
        name=f"Threshold {threshold:.2f}",
        marker={
            "color": KIDNEY_DISEASE,
            "size": 12
        }
    )

    roc_fig.update_xaxes(range=[0, 1])
    roc_fig.update_yaxes(range=[0, 1.03])

    pr_fig = px.area(
        x=recall_k,
        y=precision_k,
        labels={
            "x": "Recall",
            "y": "Precision"
        },
        title=f"Precision-Recall Curve (AP = {average_precision_kidney:.3f})"
    )

    pr_fig.update_traces(
        line_color=KIDNEY_ACCENT,
        fillcolor="rgba(35, 150, 145, 0.15)"
    )

    pr_fig.update_xaxes(range=[0, 1])
    pr_fig.update_yaxes(range=[0, 1.05])

    threshold_fig = px.line(
        threshold_metrics_df_k,
        x="Threshold",
        y=["Precision", "Recall", "F1-Score"],
        markers=True,
        title="Performance Metrics Across Thresholds"
    )

    threshold_fig.update_layout(
        xaxis_title="Classification Threshold",
        yaxis_title="Score",
        yaxis_range=[0, 1.05],
        legend_title="Metric",
        hovermode="x unified"
    )

    threshold_fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color=KIDNEY_DISEASE,
        annotation_text=f"Selected: {threshold:.2f}"
    )

    pr_fig = format_chart_kidney(pr_fig)
    threshold_fig = format_chart_kidney(threshold_fig)

    return (
        f"{accuracy:.1%}",
        f"{precision:.1%}",
        f"{recall:.1%}",
        f"{f1:.1%}",
        format_chart_kidney(confusion_fig),
        format_chart_kidney(roc_fig),
        pr_fig,
        threshold_fig
    )
# ============================================================
# 8. RUN THE APP
# ============================================================
if __name__ == "__main__":
    app.run(debug=True, port=8050)