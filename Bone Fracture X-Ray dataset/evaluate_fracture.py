
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)

# ============================================================
# 1. PATHS AND CATEGORIES
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

datadir = BASE_DIR
categories = ["fractured", "not fractured"]
img_size = 60

MODEL_PATH = os.path.join(BASE_DIR, "fracture_cnn_model.keras")

# ============================================================
# 2. LOAD TEST DATA
# ============================================================

testing_data = []

for category in categories:

    path = os.path.join(datadir, "test", category)

    class_num = categories.index(category)

    for img in os.listdir(path):

        try:
            img_array = cv2.imread(os.path.join(path, img))

            if img_array is None:
                continue

            new_array = cv2.resize(
                img_array,
                (img_size, img_size)
            )

            testing_data.append([new_array, class_num])

        except Exception as e:
            print(e)

# ============================================================
# 3. CONVERT TEST DATA TO NUMPY ARRAYS
# ============================================================

X_test = np.array([i[0] for i in testing_data])
y_test = np.array([i[1] for i in testing_data])

# Normalize images
X_test = X_test / 255.0

print("Test images:", len(X_test))
print("Test classes:", np.unique(y_test, return_counts=True))

print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

# ============================================================
# 4. LOAD SAVED CNN MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

model = load_model(MODEL_PATH)

print("\nCNN model loaded successfully!")

# ============================================================
# 5. EVALUATE TEST DATA
# ============================================================

test_loss, test_accuracy = model.evaluate(X_test, y_test)

print("\nTest Accuracy:", test_accuracy)
print("Test Loss:", test_loss)

# ============================================================
# 6. PREDICTIONS
# ============================================================

y_pred_prob = model.predict(X_test)

y_pred = np.argmax(y_pred_prob, axis=1)

# ============================================================
# 7. CONFUSION MATRIX
# ============================================================

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ============================================================
# 8. CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=categories
    )
)

print(
    "Precision per class:",
    precision_score(y_test, y_pred, average=None)
)

print(
    "Recall per class:",
    recall_score(y_test, y_pred, average=None)
)

print(
    "F1-score per class:",
    f1_score(y_test, y_pred, average=None)
)

# ============================================================
# 9. ROC-AUC SCORE
# ============================================================

# Class 1 = not fractured
y_prob = y_pred_prob[:, 1]

roc_auc = roc_auc_score(y_test, y_prob)

print("\nROC-AUC Score:", roc_auc)

# ============================================================
# 10. ROC CURVE
# ============================================================

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"ROC-AUC = {roc_auc:.4f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")

plt.legend()
plt.show()
