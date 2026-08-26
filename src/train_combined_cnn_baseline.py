"""
Phase 11: Train Combined-Dataset CNN Baseline

Project:
Real-Time Speech Emotion Recognition Using MFCC Feature Extraction and Deep Learning

Important:
- This script trains ONLY a CNN baseline on the combined dataset.
- It does NOT overwrite the original RAVDESS-only model.
- It does NOT change the Streamlit app.
- It does NOT change MFCC settings or preprocessing.
- It uses the already saved combined features from Phase 10.

Expected input feature shape:
(None, 40, 94, 3)
"""

from pathlib import Path
import sys
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    BatchNormalization,
    MaxPooling2D,
    Dropout,
    Flatten,
    Dense,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)


# ============================================================
# Global settings
# ============================================================

RANDOM_SEED = 42

EXPECTED_FEATURE_SHAPE = (40, 94, 3)
NUM_CLASSES = 8

TEST_SIZE = 0.20
VALIDATION_SIZE_FROM_TRAIN = 0.20

EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.0005

ORIGINAL_RAVDESS_CNN_ACCURACY = 0.7083
ORIGINAL_RAVDESS_CNN_MACRO_F1 = 0.7051

FAILED_RAVDESS_ATTENTION_ACCURACY = 0.6146
FAILED_RAVDESS_ATTENTION_MACRO_F1 = 0.5955


# ============================================================
# Reproducibility
# ============================================================

def set_reproducibility(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# ============================================================
# Project root finder
# ============================================================

def find_project_root() -> Path:
    """
    Finds the project root automatically.

    It searches upward from this script location until it finds:
    - dataset_combined/X.npy
    - dataset_combined/y.npy
    - dataset_combined/label_classes.npy
    """

    current_path = Path(__file__).resolve()

    for path in [current_path.parent] + list(current_path.parents):
        dataset_combined_dir = path / "dataset_combined"

        if (
            (dataset_combined_dir / "X.npy").exists()
            and (dataset_combined_dir / "y.npy").exists()
            and (dataset_combined_dir / "label_classes.npy").exists()
        ):
            return path

    raise FileNotFoundError(
        "Could not find the project root. Make sure this script is inside your project "
        "and that dataset_combined/X.npy, y.npy, and label_classes.npy exist."
    )


# ============================================================
# Data loading and checking
# ============================================================

def load_combined_data(project_root: Path):
    dataset_combined_dir = project_root / "dataset_combined"

    x_path = dataset_combined_dir / "X.npy"
    y_path = dataset_combined_dir / "y.npy"
    label_classes_path = dataset_combined_dir / "label_classes.npy"
    metadata_path = dataset_combined_dir / "combined_metadata.csv"

    print("=" * 70)
    print("Phase 11: Combined-Dataset CNN Baseline Training")
    print("=" * 70)

    print("\nLoading combined dataset files:")
    print(f"X path: {x_path}")
    print(f"y path: {y_path}")
    print(f"label_classes path: {label_classes_path}")

    X = np.load(x_path)
    y = np.load(y_path)
    label_classes = np.load(label_classes_path, allow_pickle=True)

    y = np.asarray(y).reshape(-1)

    metadata_df = None
    if metadata_path.exists():
        metadata_df = pd.read_csv(metadata_path)
        print(f"Metadata path: {metadata_path}")
    else:
        print("Metadata file was not found. Training can continue without it.")

    return X, y, label_classes, metadata_df


def validate_data(X, y, label_classes):
    print("\nChecking dataset shapes...")

    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"label_classes shape: {label_classes.shape}")
    print(f"label_classes: {label_classes}")

    if X.ndim != 4:
        raise ValueError(
            f"ERROR: X must be 4D with shape (samples, 40, 94, 3). "
            f"Current X shape is {X.shape}."
        )

    if tuple(X.shape[1:]) != EXPECTED_FEATURE_SHAPE:
        raise ValueError(
            f"ERROR: Expected each sample to have shape {EXPECTED_FEATURE_SHAPE}, "
            f"but got {X.shape[1:]}."
        )

    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"ERROR: X and y must have the same number of samples. "
            f"X has {X.shape[0]}, y has {y.shape[0]}."
        )

    if len(label_classes) != NUM_CLASSES:
        raise ValueError(
            f"ERROR: Expected {NUM_CLASSES} label classes, but got {len(label_classes)}."
        )

    unique_labels = np.unique(y)

    if len(unique_labels) != NUM_CLASSES:
        raise ValueError(
            f"ERROR: Expected {NUM_CLASSES} unique labels in y, but got {len(unique_labels)}. "
            f"Unique labels are: {unique_labels}"
        )

    expected_labels = np.arange(NUM_CLASSES)

    if not np.array_equal(unique_labels, expected_labels):
        raise ValueError(
            f"ERROR: Expected labels to be {expected_labels}, but got {unique_labels}."
        )

    if not np.issubdtype(y.dtype, np.integer):
        if np.issubdtype(y.dtype, np.number):
            y = y.astype(np.int64)
        else:
            raise ValueError(
                "ERROR: y must contain integer labels from 0 to 7."
            )

    print("\nDataset checks passed.")
    print(f"Correct CNN input shape: (None, {X.shape[1]}, {X.shape[2]}, {X.shape[3]})")

    return y.astype(np.int64)


def print_dataset_summary(y, label_classes, metadata_df=None):
    print("\n" + "=" * 70)
    print("Combined Dataset Summary")
    print("=" * 70)

    print("\nClass distribution:")
    for class_index, class_name in enumerate(label_classes):
        count = np.sum(y == class_index)
        print(f"{class_index}: {class_name:<10} -> {count} samples")

    if metadata_df is not None:
        print("\nMetadata rows:", len(metadata_df))

        if "source_dataset" in metadata_df.columns:
            print("\nSource dataset distribution:")
            print(metadata_df["source_dataset"].value_counts())

        if "emotion" in metadata_df.columns:
            print("\nEmotion distribution from metadata:")
            print(metadata_df["emotion"].value_counts())


# ============================================================
# Model architecture
# ============================================================

def build_cnn_baseline(input_shape=(40, 94, 3), num_classes=8) -> Model:
    inputs = Input(shape=input_shape, name="input_mfcc_delta_delta")

    # Block 1
    x = Conv2D(32, (3, 3), padding="same", activation="relu", name="conv_block1")(inputs)
    x = BatchNormalization(name="bn_block1")(x)
    x = MaxPooling2D(pool_size=(2, 2), name="pool_block1")(x)
    x = Dropout(0.25, name="dropout_block1")(x)

    # Block 2
    x = Conv2D(64, (3, 3), padding="same", activation="relu", name="conv_block2")(x)
    x = BatchNormalization(name="bn_block2")(x)
    x = MaxPooling2D(pool_size=(2, 2), name="pool_block2")(x)
    x = Dropout(0.30, name="dropout_block2")(x)

    # Block 3
    x = Conv2D(128, (3, 3), padding="same", activation="relu", name="conv_block3")(x)
    x = BatchNormalization(name="bn_block3")(x)
    x = MaxPooling2D(pool_size=(2, 2), name="pool_block3")(x)
    x = Dropout(0.35, name="dropout_block3")(x)

    # Classifier
    x = Flatten(name="flatten")(x)
    x = Dense(128, activation="relu", name="dense_128")(x)
    x = Dropout(0.40, name="dropout_dense_128")(x)

    x = Dense(64, activation="relu", name="dense_64")(x)
    x = Dropout(0.30, name="dropout_dense_64")(x)

    outputs = Dense(num_classes, activation="softmax", name="emotion_output")(x)

    model = Model(inputs=inputs, outputs=outputs, name="combined_cnn_baseline")

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


# ============================================================
# Plotting
# ============================================================

def plot_training_curves(history, save_path: Path):
    history_dict = history.history

    accuracy = history_dict.get("accuracy", [])
    val_accuracy = history_dict.get("val_accuracy", [])
    loss = history_dict.get("loss", [])
    val_loss = history_dict.get("val_loss", [])

    epochs_range = range(1, len(loss) + 1)

    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, accuracy, label="Training Accuracy")
    plt.plot(epochs_range, val_accuracy, label="Validation Accuracy")
    plt.title("Combined CNN Baseline Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Training Loss")
    plt.plot(epochs_range, val_loss, label="Validation Loss")
    plt.title("Combined CNN Baseline Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nTraining curves saved to: {save_path}")


def plot_confusion_matrix(cm, label_classes, save_path: Path):
    plt.figure(figsize=(10, 8))

    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Combined CNN Baseline Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(len(label_classes))
    plt.xticks(tick_marks, label_classes, rotation=45, ha="right")
    plt.yticks(tick_marks, label_classes)

    threshold = cm.max() / 2.0

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm[i, j]
            plt.text(
                j,
                i,
                str(value),
                horizontalalignment="center",
                color="white" if value > threshold else "black",
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Confusion matrix figure saved to: {save_path}")


# ============================================================
# Comparison reporting
# ============================================================

def print_comparison(test_accuracy, macro_f1, weighted_f1):
    print("\n" + "=" * 70)
    print("Comparison Against Previous Models")
    print("=" * 70)

    print("\nPrevious results:")
    print(f"Original RAVDESS-only CNN Accuracy:        {ORIGINAL_RAVDESS_CNN_ACCURACY * 100:.2f}%")
    print(f"Original RAVDESS-only CNN Macro F1-score:  {ORIGINAL_RAVDESS_CNN_MACRO_F1 * 100:.2f}%")
    print(f"Failed RAVDESS CNN+BiLSTM+Attention Accuracy:       {FAILED_RAVDESS_ATTENTION_ACCURACY * 100:.2f}%")
    print(f"Failed RAVDESS CNN+BiLSTM+Attention Macro F1-score: {FAILED_RAVDESS_ATTENTION_MACRO_F1 * 100:.2f}%")

    print("\nNew Phase 11 result:")
    print(f"Combined CNN Baseline Accuracy:            {test_accuracy * 100:.2f}%")
    print(f"Combined CNN Baseline Macro F1-score:      {macro_f1 * 100:.2f}%")
    print(f"Combined CNN Baseline Weighted F1-score:   {weighted_f1 * 100:.2f}%")

    acc_diff_original = (test_accuracy - ORIGINAL_RAVDESS_CNN_ACCURACY) * 100
    macro_diff_original = (macro_f1 - ORIGINAL_RAVDESS_CNN_MACRO_F1) * 100

    acc_diff_attention = (test_accuracy - FAILED_RAVDESS_ATTENTION_ACCURACY) * 100
    macro_diff_attention = (macro_f1 - FAILED_RAVDESS_ATTENTION_MACRO_F1) * 100

    print("\nDifference compared to original RAVDESS-only CNN:")
    print(f"Accuracy difference:       {acc_diff_original:+.2f} percentage points")
    print(f"Macro F1-score difference: {macro_diff_original:+.2f} percentage points")

    print("\nDifference compared to failed RAVDESS CNN+BiLSTM+Attention:")
    print(f"Accuracy difference:       {acc_diff_attention:+.2f} percentage points")
    print(f"Macro F1-score difference: {macro_diff_attention:+.2f} percentage points")

    print("\nInterpretation:")

    if test_accuracy > ORIGINAL_RAVDESS_CNN_ACCURACY and macro_f1 > ORIGINAL_RAVDESS_CNN_MACRO_F1:
        print(
            "The combined CNN baseline improved over the original RAVDESS-only CNN "
            "in both accuracy and macro F1-score."
        )
    elif macro_f1 > ORIGINAL_RAVDESS_CNN_MACRO_F1:
        print(
            "The combined CNN baseline improved in macro F1-score, which is important "
            "because the combined dataset is imbalanced. Accuracy did not improve in the same way."
        )
    elif test_accuracy > ORIGINAL_RAVDESS_CNN_ACCURACY:
        print(
            "The combined CNN baseline improved in accuracy, but macro F1-score did not improve. "
            "This means the model may still be struggling with one or more minority classes."
        )
    else:
        print(
            "The combined CNN baseline did not improve over the original RAVDESS-only CNN. "
            "This does not mean Phase 10 failed; it means the combined dataset is harder and may need "
            "better tuning or a stronger model in Phase 12."
        )

    if macro_f1 > FAILED_RAVDESS_ATTENTION_MACRO_F1:
        print(
            "The combined CNN baseline is better than the failed RAVDESS-only CNN+BiLSTM+Attention "
            "experiment based on macro F1-score."
        )


# ============================================================
# Main training pipeline
# ============================================================

def main():
    set_reproducibility(RANDOM_SEED)

    project_root = find_project_root()

    dataset_combined_dir = project_root / "dataset_combined"
    models_combined_dir = project_root / "models_combined"
    figures_dir = project_root / "reports" / "figures"

    models_combined_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    model_save_path = models_combined_dir / "emotion_model_combined_cnn_baseline.h5"
    training_curves_path = figures_dir / "combined_cnn_baseline_training_curves.png"
    confusion_matrix_path = figures_dir / "combined_cnn_baseline_confusion_matrix.png"

    original_model_path = project_root / "models" / "emotion_model.h5"

    print(f"\nProject root: {project_root}")
    print(f"Combined dataset directory: {dataset_combined_dir}")
    print(f"Combined models directory: {models_combined_dir}")
    print(f"Figures directory: {figures_dir}")

    print("\nSafety check:")
    print(f"This script will save the new model to: {model_save_path}")
    print(f"This script will NOT overwrite: {original_model_path}")

    X, y, label_classes, metadata_df = load_combined_data(project_root)
    y = validate_data(X, y, label_classes)
    print_dataset_summary(y, label_classes, metadata_df)

    print("\n" + "=" * 70)
    print("Train / Validation / Test Split")
    print("=" * 70)

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y,
        shuffle=True,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=VALIDATION_SIZE_FROM_TRAIN,
        random_state=RANDOM_SEED,
        stratify=y_train_val,
        shuffle=True,
    )

    print(f"Training set shape:   X={X_train.shape}, y={y_train.shape}")
    print(f"Validation set shape: X={X_val.shape}, y={y_val.shape}")
    print(f"Test set shape:       X={X_test.shape}, y={y_test.shape}")

    print("\nTraining class distribution:")
    for class_index, class_name in enumerate(label_classes):
        count = np.sum(y_train == class_index)
        print(f"{class_index}: {class_name:<10} -> {count} samples")

    print("\n" + "=" * 70)
    print("Class Weights")
    print("=" * 70)

    class_indices = np.unique(y_train)

    class_weights_array = compute_class_weight(
        class_weight="balanced",
        classes=class_indices,
        y=y_train,
    )

    class_weight_dict = {
        int(class_index): float(weight)
        for class_index, weight in zip(class_indices, class_weights_array)
    }

    print("Computed class weights:")
    for class_index, weight in class_weight_dict.items():
        print(f"{class_index}: {label_classes[class_index]:<10} -> {weight:.4f}")

    print("\n" + "=" * 70)
    print("Building CNN Baseline Model")
    print("=" * 70)

    model = build_cnn_baseline(
        input_shape=EXPECTED_FEATURE_SHAPE,
        num_classes=NUM_CLASSES,
    )

    model.summary()

    print("\nMonitor choice:")
    print(
        "Callbacks monitor val_loss because validation loss is usually more stable than "
        "validation accuracy and helps reduce overfitting."
    )

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=15,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=6,
            min_lr=1e-6,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(model_save_path),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=False,
            mode="min",
            verbose=1,
        ),
    ]

    print("\n" + "=" * 70)
    print("Training Started")
    print("=" * 70)

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1,
    )

    plot_training_curves(history, training_curves_path)

    print("\n" + "=" * 70)
    print("Loading Best Saved Model")
    print("=" * 70)

    best_model = tf.keras.models.load_model(model_save_path)
    print(f"Best model loaded from: {model_save_path}")

    print("\n" + "=" * 70)
    print("Final Test Evaluation")
    print("=" * 70)

    test_loss, test_accuracy = best_model.evaluate(X_test, y_test, verbose=0)

    y_pred_probs = best_model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")

    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
    print(f"Macro F1-score: {macro_f1 * 100:.2f}%")
    print(f"Weighted F1-score: {weighted_f1 * 100:.2f}%")

    print("\nClassification Report:")
    report = classification_report(
        y_test,
        y_pred,
        labels=np.arange(NUM_CLASSES),
        target_names=[str(label) for label in label_classes],
        digits=4,
        zero_division=0,
    )
    print(report)

    print("\nConfusion Matrix:")
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=np.arange(NUM_CLASSES),
    )
    print(cm)

    plot_confusion_matrix(cm, label_classes, confusion_matrix_path)

    print_comparison(test_accuracy, macro_f1, weighted_f1)

    print("\n" + "=" * 70)
    print("Phase 11 Completed")
    print("=" * 70)
    print(f"Best combined CNN baseline model saved to: {model_save_path}")
    print(f"Training curves saved to: {training_curves_path}")
    print(f"Confusion matrix saved to: {confusion_matrix_path}")
    print("\nNext step after reviewing results: decide whether Phase 12 should train CNN + BiLSTM + Attention on the combined dataset.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\n" + "=" * 70)
        print("ERROR")
        print("=" * 70)
        print(error)
        sys.exit(1)