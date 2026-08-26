from pathlib import Path
import shutil
import sys
import random

import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
import tensorflow as tf

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    BatchNormalization,
    MaxPooling2D,
    Dropout,
    Permute,
    Reshape,
    Bidirectional,
    LSTM,
    Dense,
    Softmax,
    Multiply,
    Lambda,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint


# ============================================================
# Phase 9: CNN + BiLSTM + Attention Training
# ============================================================

SEED = 42
EXPECTED_FEATURE_SHAPE = (40, 94, 3)
NUM_CLASSES = 8

BASELINE_ACCURACY = 70.83
BASELINE_MACRO_F1 = 70.51

EPOCHS = 100
BATCH_SIZE = 32
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20

NEW_MODEL_NAME = "emotion_model_cnn_bilstm_attention.h5"
BASELINE_BACKUP_NAME = "emotion_model_cnn_baseline.h5"


def set_seeds(seed=42):
    """
    Makes results more stable between runs.
    Results may still vary slightly depending on TensorFlow/GPU behavior.
    """
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def find_project_root():
    """
    Finds the project root automatically by searching for dataset/X.npy.
    This allows the script to work whether it is run from the project root
    or another folder inside the project.
    """
    current = Path.cwd().resolve()

    for path in [current] + list(current.parents):
        if (path / "dataset" / "X.npy").exists():
            return path

    raise FileNotFoundError(
        "Could not find dataset/X.npy. "
        "Make sure you run this script from inside your project folder."
    )


def backup_baseline_model(models_dir):
    """
    Keeps the original CNN baseline model safe.
    It copies models/emotion_model.h5 to models/emotion_model_cnn_baseline.h5
    only if the backup does not already exist.
    """
    old_model_path = models_dir / "emotion_model.h5"
    backup_path = models_dir / BASELINE_BACKUP_NAME

    if old_model_path.exists() and not backup_path.exists():
        shutil.copy2(old_model_path, backup_path)
        print(f"Baseline model backed up to: {backup_path}")
    elif backup_path.exists():
        print(f"Baseline backup already exists: {backup_path}")
    else:
        print("WARNING: models/emotion_model.h5 was not found, so no baseline backup was created.")


def load_and_check_data(project_root):
    dataset_dir = project_root / "dataset"

    x_path = dataset_dir / "X.npy"
    y_path = dataset_dir / "y.npy"
    label_classes_path = dataset_dir / "label_classes.npy"

    print("Loading saved features...")
    print(f"X path: {x_path}")
    print(f"y path: {y_path}")
    print(f"label classes path: {label_classes_path}")

    if not x_path.exists():
        raise FileNotFoundError(f"Missing file: {x_path}")
    if not y_path.exists():
        raise FileNotFoundError(f"Missing file: {y_path}")
    if not label_classes_path.exists():
        raise FileNotFoundError(f"Missing file: {label_classes_path}")

    X = np.load(x_path)
    y = np.load(y_path)
    label_classes = np.load(label_classes_path, allow_pickle=True)

    print("\nData loaded successfully.")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"label_classes shape: {label_classes.shape}")
    print(f"label_classes: {label_classes}")

    if X.ndim != 4:
        raise ValueError(
            f"ERROR: X must be 4D with shape (samples, 40, 94, 3). "
            f"Current X shape: {X.shape}"
        )

    if X.shape[1:] != EXPECTED_FEATURE_SHAPE:
        raise ValueError(
            f"ERROR: Expected feature shape per sample to be {EXPECTED_FEATURE_SHAPE}, "
            f"but got {X.shape[1:]}. Do not add/remove channels or regenerate features."
        )

    if len(y) != len(X):
        raise ValueError(
            f"ERROR: X and y sample counts do not match. "
            f"X samples: {len(X)}, y samples: {len(y)}"
        )

    unique_classes = np.unique(y)
    if len(unique_classes) != NUM_CLASSES:
        raise ValueError(
            f"ERROR: Expected {NUM_CLASSES} classes, but found {len(unique_classes)}: {unique_classes}"
        )

    if len(label_classes) != NUM_CLASSES:
        raise ValueError(
            f"ERROR: label_classes.npy should contain {NUM_CLASSES} classes, "
            f"but found {len(label_classes)}."
        )

    print("\nAll shape checks passed.")
    print(f"Correct model input shape: (None, {EXPECTED_FEATURE_SHAPE[0]}, {EXPECTED_FEATURE_SHAPE[1]}, {EXPECTED_FEATURE_SHAPE[2]})")

    return X.astype("float32"), y.astype("int64"), label_classes


def build_cnn_bilstm_attention_model(input_shape=(40, 94, 3), num_classes=8):
    inputs = Input(shape=input_shape, name="mfcc_delta_delta_input")

    # CNN block 1
    x = Conv2D(32, (3, 3), padding="same", activation="relu", name="conv2d_32")(inputs)
    x = BatchNormalization(name="bn_1")(x)
    x = MaxPooling2D(pool_size=(2, 1), name="pool_1")(x)
    x = Dropout(0.25, name="dropout_1")(x)

    # CNN block 2
    x = Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2d_64")(x)
    x = BatchNormalization(name="bn_2")(x)
    x = MaxPooling2D(pool_size=(2, 1), name="pool_2")(x)
    x = Dropout(0.30, name="dropout_2")(x)

    # CNN block 3
    x = Conv2D(128, (3, 3), padding="same", activation="relu", name="conv2d_128")(x)
    x = BatchNormalization(name="bn_3")(x)
    x = Dropout(0.35, name="dropout_3")(x)

    # Current shape should be: (None, 10, 94, 128)
    # We want time dimension 94 to become the sequence length.
    x = Permute((2, 1, 3), name="permute_time_first")(x)

    # Shape becomes: (None, 94, 10, 128)
    # Reshape to sequence: (None, 94, 10 * 128)
    x = Reshape((94, 10 * 128), name="reshape_to_sequence")(x)

    # BiLSTM temporal modeling
    x = Bidirectional(
        LSTM(64, return_sequences=True),
        name="bilstm_64"
    )(x)
    x = Dropout(0.35, name="dropout_lstm_1")(x)

    x = Bidirectional(
        LSTM(32, return_sequences=True),
        name="bilstm_32"
    )(x)
    x = Dropout(0.30, name="dropout_lstm_2")(x)

    # Attention mechanism
    attention_scores = Dense(1, name="attention_scores")(x)
    attention_weights = Softmax(axis=1, name="attention_weights")(attention_scores)

    weighted_sequence = Multiply(name="apply_attention")([x, attention_weights])

    context_vector = Lambda(
        lambda tensor: tf.reduce_sum(tensor, axis=1),
        name="attention_context_vector"
    )(weighted_sequence)

    # Classifier
    x = Dense(128, activation="relu", name="dense_128")(context_vector)
    x = Dropout(0.40, name="dropout_dense_1")(x)

    x = Dense(64, activation="relu", name="dense_64")(x)
    x = Dropout(0.30, name="dropout_dense_2")(x)

    outputs = Dense(num_classes, activation="softmax", name="emotion_output")(x)

    model = Model(inputs=inputs, outputs=outputs, name="CNN_BiLSTM_Attention_SER")

    model.compile(
        optimizer=Adam(learning_rate=0.0005),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def plot_training_curves(history, save_path):
    acc = history.history.get("accuracy", [])
    val_acc = history.history.get("val_accuracy", [])
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])

    epochs_range = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label="Training Accuracy")
    plt.plot(epochs_range, val_acc, label="Validation Accuracy")
    plt.title("CNN + BiLSTM + Attention Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Training Loss")
    plt.plot(epochs_range, val_loss, label="Validation Loss")
    plt.title("CNN + BiLSTM + Attention Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Training curves saved to: {save_path}")


def plot_confusion_matrix(cm, label_classes, save_path):
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest")
    plt.title("CNN + BiLSTM + Attention Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(len(label_classes))
    plt.xticks(tick_marks, label_classes, rotation=45, ha="right")
    plt.yticks(tick_marks, label_classes)

    threshold = cm.max() / 2.0

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black"
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Confusion matrix figure saved to: {save_path}")


def print_comparison(new_accuracy_percent, new_macro_f1_percent):
    print("\n" + "=" * 70)
    print("Comparison Against Baseline CNN")
    print("=" * 70)

    print(f"Baseline CNN Accuracy:          {BASELINE_ACCURACY:.2f}%")
    print(f"New Model Accuracy:             {new_accuracy_percent:.2f}%")
    print(f"Accuracy Difference:            {new_accuracy_percent - BASELINE_ACCURACY:+.2f}%")

    print(f"\nBaseline CNN Macro F1-score:    {BASELINE_MACRO_F1:.2f}%")
    print(f"New Model Macro F1-score:       {new_macro_f1_percent:.2f}%")
    print(f"Macro F1 Difference:            {new_macro_f1_percent - BASELINE_MACRO_F1:+.2f}%")

    if new_accuracy_percent > BASELINE_ACCURACY and new_macro_f1_percent > BASELINE_MACRO_F1:
        print("\nResult: The new CNN + BiLSTM + Attention model improved over the baseline.")
    elif new_accuracy_percent > BASELINE_ACCURACY or new_macro_f1_percent > BASELINE_MACRO_F1:
        print("\nResult: The new model partially improved, but not on both main metrics.")
    else:
        print("\nResult: The new model did not improve over the baseline in this run.")

    print("\nImportant:")
    print("Do NOT replace models/emotion_model.h5 or update Streamlit yet.")
    print("First send the results back for analysis.")


def main():
    set_seeds(SEED)

    print("=" * 70)
    print("Phase 9: Train CNN + BiLSTM + Attention Model")
    print("=" * 70)

    project_root = find_project_root()
    print(f"Project root: {project_root}")

    dataset_dir = project_root / "dataset"
    models_dir = project_root / "models"
    reports_dir = project_root / "reports"
    figures_dir = reports_dir / "figures"

    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    backup_baseline_model(models_dir)

    X, y, label_classes = load_and_check_data(project_root)

    print("\nSplitting data...")
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=VALIDATION_SIZE,
        random_state=SEED,
        stratify=y_train_full
    )

    print(f"Training set shape:   {X_train.shape}")
    print(f"Validation set shape: {X_val.shape}")
    print(f"Test set shape:       {X_test.shape}")

    print("\nClass distribution check:")
    print(f"Train classes: {np.bincount(y_train, minlength=NUM_CLASSES)}")
    print(f"Val classes:   {np.bincount(y_val, minlength=NUM_CLASSES)}")
    print(f"Test classes:  {np.bincount(y_test, minlength=NUM_CLASSES)}")

    print("\nBuilding model...")
    model = build_cnn_bilstm_attention_model(
        input_shape=EXPECTED_FEATURE_SHAPE,
        num_classes=NUM_CLASSES
    )

    print("\nModel summary:")
    model.summary()

    new_model_path = models_dir / NEW_MODEL_NAME
    training_curves_path = figures_dir / "cnn_bilstm_attention_training_curves.png"
    confusion_matrix_path = figures_dir / "cnn_bilstm_attention_confusion_matrix.png"

    callbacks = [
        EarlyStopping(
            monitor="val_accuracy",
            patience=15,
            mode="max",
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=6,
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=str(new_model_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1
        )
    ]

    print("\nStarting training...")
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    plot_training_curves(history, training_curves_path)

    print("\nEvaluating best model on test set...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)

    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    final_accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    final_accuracy_percent = final_accuracy * 100
    macro_f1_percent = macro_f1 * 100

    print("\n" + "=" * 70)
    print("Final Test Results")
    print("=" * 70)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy from model.evaluate: {test_accuracy * 100:.2f}%")
    print(f"Test Accuracy from sklearn:        {final_accuracy_percent:.2f}%")
    print(f"Macro F1-score:                    {macro_f1_percent:.2f}%")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=[str(label) for label in label_classes],
            digits=4
        )
    )

    cm = confusion_matrix(y_test, y_pred)

    print("\nConfusion Matrix:")
    print(cm)

    plot_confusion_matrix(cm, label_classes, confusion_matrix_path)

    print(f"\nBest model saved to: {new_model_path}")
    print(f"Training curves saved to: {training_curves_path}")
    print(f"Confusion matrix saved to: {confusion_matrix_path}")

    print_comparison(final_accuracy_percent, macro_f1_percent)

    print("\nFinished Phase 9 training.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\n" + "=" * 70)
        print("ERROR")
        print("=" * 70)
        print(error)
        sys.exit(1)