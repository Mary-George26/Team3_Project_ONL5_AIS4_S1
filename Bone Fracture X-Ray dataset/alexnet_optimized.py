
import os
import gc
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

TRAIN_DIR = "train"
VAL_DIR = "val"
TEST_DIR = "test"

categories = ["fractured", "not fractured"]

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15

ORIGINAL_MODEL_PATH = "model_results/saved_models/AlexNet.keras"

RESULTS_DIR = "alexnet_optimized"

os.makedirs(RESULTS_DIR, exist_ok=True)

# Check original model

if not os.path.exists(ORIGINAL_MODEL_PATH):
    raise FileNotFoundError(
        f"Original model not found: {ORIGINAL_MODEL_PATH}"
    )

# ============================================================
# 2. LOAD ORIGINAL MODEL
# ============================================================

model = load_model(ORIGINAL_MODEL_PATH)

print("\nOriginal AlexNet loaded successfully.")

model.summary()

# ============================================================
# 3. DATA GENERATORS
# ============================================================

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=10,
    zoom_range=0.1
)

eval_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)

# ============================================================
# 4. LOAD TRAINING DATA
# ============================================================

train_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    classes=categories,
    class_mode="sparse",
    shuffle=True
)

# ============================================================
# 5. LOAD TRAIN DATA WITHOUT AUGMENTATION
# ============================================================

train_eval_data = eval_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    classes=categories,
    class_mode="sparse",
    shuffle=False
)

# ============================================================
# 6. LOAD VALIDATION DATA
# ============================================================

val_data = eval_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    classes=categories,
    class_mode="sparse",
    shuffle=False
)

# ============================================================
# 7. LOAD TEST DATA
# ============================================================

test_data = eval_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    classes=categories,
    class_mode="sparse",
    shuffle=False
)

print("\nClass indices:", train_data.class_indices)

# ============================================================
# 8. BASELINE VALIDATION
# ============================================================

print("\nEvaluating original model before fine-tuning...")

val_data.reset()

baseline_loss, baseline_accuracy = model.evaluate(
    val_data,
    verbose=1
)

print("\nOriginal Validation Accuracy:", baseline_accuracy)
print("Original Validation Loss:", baseline_loss)

# ============================================================
# 9. COMPILE ORIGINAL MODEL
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# ============================================================
# 10. CALLBACKS
# ============================================================

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=1e-6,
    verbose=1
)

checkpoint = ModelCheckpoint(
    os.path.join(
        RESULTS_DIR,
        "best_alexnet_optimized.keras"
    ),
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

# ============================================================
# 11. CONTINUE TRAINING
# ============================================================

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=[
        early_stopping,
        reduce_lr,
        checkpoint
    ],
    verbose=1
)

# ============================================================
# 12. LOAD BEST MODEL
# ============================================================

model = load_model(
    os.path.join(
        RESULTS_DIR,
        "best_alexnet_optimized.keras"
    )
)

# ============================================================
# 13. EVALUATE TRAINING DATA
# ============================================================

train_eval_data.reset()

train_loss, train_accuracy = model.evaluate(
    train_eval_data,
    verbose=0
)

# ============================================================
# 14. EVALUATE VALIDATION DATA
# ============================================================

val_data.reset()

val_loss, val_accuracy = model.evaluate(
    val_data,
    verbose=0
)

# ============================================================
# 15. EVALUATE TEST DATA
# ============================================================

test_data.reset()

test_loss, test_accuracy = model.evaluate(
    test_data,
    verbose=0
)

# ============================================================
# 16. PREDICTIONS
# ============================================================

test_data.reset()

y_pred_prob = model.predict(
    test_data,
    verbose=0
)

y_pred = np.argmax(
    y_pred_prob,
    axis=1
)

y_test = test_data.classes

# ============================================================
# 17. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)

cm_df = pd.DataFrame(
    cm,
    index=categories,
    columns=categories
)

cm_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "confusion_matrix.csv"
    )
)

# ============================================================
# 18. CLASSIFICATION REPORT
# ============================================================

report_text = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=categories,
    zero_division=0
)

report_dict = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=categories,
    zero_division=0,
    output_dict=True
)

print("\nClassification Report:")
print(report_text)

with open(
    os.path.join(
        RESULTS_DIR,
        "classification_report.txt"
    ),
    "w"
) as file:
    file.write(report_text)

# ============================================================
# 19. EXTRACT METRICS
# ============================================================

precision = report_dict["weighted avg"]["precision"]
recall = report_dict["weighted avg"]["recall"]
f1_score = report_dict["weighted avg"]["f1-score"]

# ============================================================
# 20. FINAL RESULTS
# ============================================================

final_results = pd.DataFrame([{
    "Model": "Optimized AlexNet",
    "Original Validation Accuracy": baseline_accuracy,
    "Train Accuracy": train_accuracy,
    "Validation Accuracy": val_accuracy,
    "Test Accuracy": test_accuracy,
    "Test Loss": test_loss,
    "Precision": precision,
    "Recall": recall,
    "F1-Score": f1_score
}])

print("\n" + "=" * 70)
print("OPTIMIZED ALEXNET FINAL RESULTS")
print("=" * 70)

print(
    final_results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

final_results.to_csv(
    os.path.join(
        RESULTS_DIR,
        "final_results.csv"
    ),
    index=False
)

# ============================================================
# 21. SAVE FINAL MODEL
# ============================================================

model.save(
    os.path.join(
        RESULTS_DIR,
        "final_alexnet_optimized.keras"
    )
)

print("\nTraining completed.")
print("Results saved in:", RESULTS_DIR)

# ============================================================
# 22. CLEAR MEMORY
# ============================================================

del train_data
del train_eval_data
del val_data
del test_data
del y_pred_prob
del y_pred
del y_test

gc.collect()
tf.keras.backend.clear_session()
