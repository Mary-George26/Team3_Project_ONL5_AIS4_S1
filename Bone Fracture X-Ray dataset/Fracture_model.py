import os
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout,
    GlobalAveragePooling2D
)

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import (
    MobileNetV2,
    ResNet50,
    DenseNet121,
    EfficientNetB0
)

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess

from tensorflow.keras.callbacks import (
    EarlyStopping,
    #بتراقب أداء الموديل، ولو الأداء مش بيتحسن لفترة معينة، توقف التدريب بدل ما نكمل عدد الـ Epochs كلها
    ReduceLROnPlateau
    #بتراقب أداء الموديل، ولو التحسن وقف، تقلل Learning Rate علشان تساعد الموديل على مواصلة التحسن.
)

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

# 2. CONFIGURATION

DATA_DIR = "."
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
TEST_DIR = os.path.join(DATA_DIR, "test")

categories = ["fractured", "not fractured"]

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
# بدل ما نعالج كل الصور مرة واحدة، بنقسمها إلى مجموعات
EPOCHS = 20

RESULTS_DIR = "model_results"
MODELS_DIR = os.path.join(RESULTS_DIR, "saved_models")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
#os.makedirs وظيفتها إنشاء فولدر

# Check dataset folders

for folder in [TRAIN_DIR, VAL_DIR, TEST_DIR]:

    if not os.path.isdir(folder):
        raise FileNotFoundError(
            f"Folder not found: {folder}"
        )
print("TensorFlow version:", tf.__version__)
print("\nDataset folders found successfully.")
# ============================================================
# 3. CUSTOM CNN MODEL
# ============================================================
def build_custom_cnn():

    model = Sequential([

        Input(shape=(224, 224, 3)),
        Conv2D(
            32,      #عدد الـ Filters
            (3, 3),  #ده حجم الفلتر أو الـ Kernel Size
            activation="relu",
            padding="same"
        ),
        MaxPooling2D((2, 2)),
        Conv2D(
            64,
            (3, 3),
            activation="relu",
            padding="same"
        ),
        MaxPooling2D((2, 2)),
        Conv2D(
            128,
            (3, 3),
            activation="relu",
            padding="same"
        ),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.4),    #بنوقف عشوائيًا 40% من الوحدات أثناء التدريب.
                        #الهدف تقليل Overfitting
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(2, activation="softmax")

    ])
    return model
# ============================================================
# 4. ALEXNET-INSPIRED MODEL
# ============================================================

def build_alexnet():

    model = Sequential([
        Input(shape=(224, 224, 3)),
        Conv2D(
            96,
            (11, 11),
            strides=4,    #الفلتر بيتحرك 4 خطوات في كل مرة
            activation="relu",
            padding="same"
        ),
        MaxPooling2D(
            pool_size=(3, 3),
            strides=2
        ),
        Conv2D(
            256,
            (5, 5),
            activation="relu",
            padding="same"
        ),
        MaxPooling2D(
            pool_size=(3, 3),
            strides=2
        ),
        Conv2D(
            384,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        Conv2D(
            384,
            (3, 3),
            activation="relu",
            padding="same"
        ),
        Conv2D(
            256,
            (3, 3),
            activation="relu",
            padding="same"
        ),
        MaxPooling2D(
            pool_size=(3, 3),
            strides=2
        ),
        GlobalAveragePooling2D(),
        #بدل ما نستخدم Flatten ونحوّل كل القيم إلى متجه طويل، بنحسب متوسط كل Feature Map.
        #وده بيقلل عدد القيم اللي هتدخل لطبقات Dense
        Dense(512, activation="relu"),
        Dropout(0.5),
        Dense(256, activation="relu"),
        Dropout(0.5),
        Dense(2, activation="softmax")

    ])
    return model
# ============================================================
# 5. TRANSFER LEARNING MODEL
# ============================================================

def build_transfer_model(base_model):

    base_model.trainable = False

    inputs = Input(shape=(224, 224, 3))
    x = base_model(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.4)(x)
    x = Dense(64, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(2, activation="softmax")(x)
    model = Model(inputs, outputs)

    return model
# ============================================================
# 6. DEFINE SIX MODELS
# ============================================================

models_config = {

    "Custom CNN": {
        "builder": build_custom_cnn,
        "preprocess": None
    },

    "AlexNet": {
        "builder": build_alexnet,
        "preprocess": None
    },

    "MobileNetV2": {
        "builder": lambda: build_transfer_model(
            MobileNetV2(
                weights="imagenet",
                include_top=False,
                input_shape=(224, 224, 3)
            )
        ),
        "preprocess": mobilenet_preprocess
    },

    "ResNet50": {
        "builder": lambda: build_transfer_model(
            ResNet50(
                weights="imagenet",
                include_top=False,
                input_shape=(224, 224, 3)
            )
        ),
        "preprocess": resnet_preprocess
    },

    "DenseNet121": {
        "builder": lambda: build_transfer_model(
            DenseNet121(
                weights="imagenet",
                include_top=False,
                input_shape=(224, 224, 3)
            )
        ),
        "preprocess": densenet_preprocess
    },

    "EfficientNetB0": {
        "builder": lambda: build_transfer_model(
            EfficientNetB0(
                weights="imagenet",
                include_top=False,
                input_shape=(224, 224, 3)
            )
        ),
        "preprocess": efficientnet_preprocess
    }

}
# ============================================================
# 7. RESULTS LIST
# ============================================================
results = []

# ============================================================
# 8. TRAIN AND EVALUATE ALL MODELS
# ============================================================

for model_name, config in models_config.items():

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    # Clear previous model from memory

    tf.keras.backend.clear_session()
    gc.collect()

    # --------------------------------------------------------
    # 8.1 DATA PREPROCESSING
    # --------------------------------------------------------

    preprocess_function = config["preprocess"]
    
    # Custom CNN and AlexNet

    if preprocess_function is None:

        train_datagen = ImageDataGenerator(
            rescale=1.0 / 255,
            rotation_range=10,
            zoom_range=0.1
        )

        train_eval_datagen = ImageDataGenerator(
            rescale=1.0 / 255
        )

        val_datagen = ImageDataGenerator(
            rescale=1.0 / 255
        )

        test_datagen = ImageDataGenerator(
            rescale=1.0 / 255
        )

    # Transfer Learning models
    else:

        train_datagen = ImageDataGenerator(
            preprocessing_function=preprocess_function,
            rotation_range=10,
            zoom_range=0.1
        )

        train_eval_datagen = ImageDataGenerator(
            preprocessing_function=preprocess_function
        )

        val_datagen = ImageDataGenerator(
            preprocessing_function=preprocess_function
        )

        test_datagen = ImageDataGenerator(
            preprocessing_function=preprocess_function
        )
    # --------------------------------------------------------
    # 8.2 LOAD TRAINING DATA
    # --------------------------------------------------------

    train_data = train_datagen.flow_from_directory(

        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        classes=categories,
        class_mode="sparse",
        shuffle=True

    )
    # --------------------------------------------------------
    # 8.3 LOAD TRAIN DATA WITHOUT AUGMENTATION
    # --------------------------------------------------------

    train_eval_data = train_eval_datagen.flow_from_directory(

        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        classes=categories,
        class_mode="sparse",
        shuffle=False

    )

    # --------------------------------------------------------
    # 8.4 LOAD VALIDATION DATA
    # --------------------------------------------------------

    val_data = val_datagen.flow_from_directory(

        VAL_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        classes=categories,
        class_mode="sparse",
        shuffle=False

    )

    # --------------------------------------------------------
    # 8.5 LOAD TEST DATA
    # --------------------------------------------------------

    test_data = test_datagen.flow_from_directory(

        TEST_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        classes=categories,
        class_mode="sparse",
        shuffle=False

    )
    print("\nClass indices:", train_data.class_indices)

    # --------------------------------------------------------
    # 8.6 BUILD MODEL
    # --------------------------------------------------------

    model = config["builder"]()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]

    )
     model.summary()
    
    # --------------------------------------------------------
    # 8.7 CALLBACKS
    # --------------------------------------------------------

    early_stopping = EarlyStopping(

        monitor="val_accuracy",
        mode="max",
        patience=5,
        restore_best_weights=True

    )

    reduce_lr = ReduceLROnPlateau(

        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-5,
        verbose=1

    )

    # --------------------------------------------------------
    # 8.8 TRAIN MODEL
    # --------------------------------------------------------

    history = model.fit(

        train_data,
        validation_data=val_data,
        epochs=EPOCHS,
        callbacks=[
            early_stopping,
            reduce_lr
        ],

        verbose=1
    )

    # --------------------------------------------------------
    # 8.9 SAVE MODEL
    # --------------------------------------------------------

    model_filename = model_name.replace(" ", "_") + ".keras"
    model_path = os.path.join(
        MODELS_DIR,
        model_filename
    )
    model.save(model_path)

    print("\nModel saved:", model_path)

    # --------------------------------------------------------
    # 8.10 EVALUATE TRAINING DATA
    # --------------------------------------------------------

    train_eval_data.reset()

    train_loss, train_accuracy = model.evaluate(
        train_eval_data,
        verbose=0
    )

    # --------------------------------------------------------
    # 8.11 EVALUATE VALIDATION DATA
    # --------------------------------------------------------

    val_data.reset()

    val_loss, val_accuracy = model.evaluate(
        val_data,
        verbose=0

    )
    best_val_accuracy = max(
        history.history["val_accuracy"]
    )

    # --------------------------------------------------------
    # 8.12 EVALUATE TEST DATA
    # --------------------------------------------------------

    test_data.reset()
    test_loss, test_accuracy = model.evaluate(
        test_data,
        verbose=0
    )

    # --------------------------------------------------------
    # 8.13 PREDICTIONS
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # 8.14 CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    print("\nConfusion Matrix:")
    print(cm)

    # --------------------------------------------------------
    # 8.15 CLASSIFICATION REPORT
    # --------------------------------------------------------

    report = classification_report(

        y_test,
        y_pred,
        labels=[0, 1],
        target_names=categories,
        zero_division=0,
        output_dict=True
    )

    print("\nClassification Report:")

    print(

        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=categories,
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # 8.16 EXTRACT WEIGHTED METRICS
    # --------------------------------------------------------

    weighted_precision = report["weighted avg"]["precision"]
    weighted_recall = report["weighted avg"]["recall"]
    weighted_f1 = report["weighted avg"]["f1-score"]

    # --------------------------------------------------------
    # 8.17 STORE RESULTS
    # --------------------------------------------------------

    results.append({

        "Model": model_name,
        "Train Accuracy": train_accuracy,
        "Validation Accuracy": val_accuracy,
        "Best Validation Accuracy": best_val_accuracy,
        "Test Accuracy": test_accuracy,
        "Test Loss": test_loss,
        "Precision": weighted_precision,
        "Recall": weighted_recall,
        "F1-Score": weighted_f1
    })

    # Save results after every model

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(

        by="Best Validation Accuracy",
        ascending=False

    )

    results_csv_path = os.path.join(
        RESULTS_DIR,
        "model_comparison_results.csv"
    )

    results_df.to_csv(
        results_csv_path,
        index=False
    )

    # --------------------------------------------------------
    # 8.18 PLOT ACCURACY
    # --------------------------------------------------------

    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history["accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        history.history["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.title(model_name + " Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    accuracy_plot_path = os.path.join(
        PLOTS_DIR,
        model_name.replace(" ", "_") + "_accuracy.png"
    )

    plt.savefig(
        accuracy_plot_path,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    # --------------------------------------------------------
    # 8.19 PLOT LOSS
    # --------------------------------------------------------

    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.title(model_name + " Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    loss_plot_path = os.path.join(
        PLOTS_DIR,
        model_name.replace(" ", "_") + "_loss.png"
    )
    plt.savefig(
        loss_plot_path,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    # --------------------------------------------------------
    # 8.20 PRINT MODEL RESULTS
    # --------------------------------------------------------

    print("\nResults for", model_name)
    print("Train Accuracy:", train_accuracy)
    print("Validation Accuracy:", val_accuracy)
    print("Best Validation Accuracy:", best_val_accuracy)
    print("Test Accuracy:", test_accuracy)
    print("Test Loss:", test_loss)
    print("Precision:", weighted_precision)
    print("Recall:", weighted_recall)
    print("F1-Score:", weighted_f1)

    # --------------------------------------------------------
    # 8.21 CLEAR MEMORY
    # --------------------------------------------------------

    del model
    del history
    del train_data
    del train_eval_data
    del val_data
    del test_data
    del y_pred_prob
    del y_pred
    del y_test

    gc.collect()
    tf.keras.backend.clear_session()
# ============================================================
# 9. FINAL MODEL COMPARISON
# ============================================================

final_results = pd.DataFrame(results)

final_results = final_results.sort_values(

    by="Best Validation Accuracy",
    ascending=False

)


print("\n" + "=" * 80)
print("FINAL MODEL COMPARISON")
print("=" * 80)
print(

    final_results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# ===========================================================
# 10. SAVE FINAL RESULTS
# ============================================================

final_results.to_csv(

    os.path.join(
        RESULTS_DIR,
        "final_model_comparison.csv"
    ),
    index=False
)

print("\nAll models have been trained and evaluated.")
print("\nResults saved in:", RESULTS_DIR)
print("\nSaved models folder:", MODELS_DIR)
print("\nSaved plots folder:", PLOTS_DIR)
