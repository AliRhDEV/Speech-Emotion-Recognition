"""
Phase 12: Train CNN + BiLSTM + Attention on the Combined Dataset

Project:
Real-Time Speech Emotion Recognition Using MFCC Feature Extraction and Deep Learning

This script trains a new deep learning experiment using the already extracted
combined MFCC + Delta + Delta-Delta features.

Important:
- Does NOT extract features again.
- Does NOT overwrite the original RAVDESS-only models.
- Does NOT overwrite the Phase 11 combined CNN baseline model.
- Uses the saved combined normalization files.
- Uses class weights because the combined dataset is imbalanced.
"""

import os
import sys
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score
)

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam


# ============================================================
# Reproducibility
# ============================================================

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


# ============================================================
# Constants
# ============================================================

EXPECTED_FEATURE_SHAPE = (40, 94, 3)
NUM_CLASSES = 8

TEST_SIZE = 0.20
VALIDATION_SIZE_FROM_TRAIN = 0.20

BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.0003

PHASE11_BASELINE_ACCURACY = 66.97
PHASE11_BASELINE_MACRO_F1 = 68.89
PHASE11_BASELINE_WEIGHTED_F1 = 66.93

RAVDESS_CNN_ACCURACY = 70.83
RAVDESS_CNN_MACRO_F1 = 70.51

FAILED_RAVDESS_ATTENTION_ACCURACY = 61.46
FAILED_RAVDESS_ATTENTION_MACRO_F1 = 59.55


# ============================================================
# Utility Functions
# ============================================================

def find_project_root():
    """
    Finds the project root automatically by looking for dataset_combined/X.npy.
    This makes the script work whether it is launched from the root folder
    or from another folder.
    """
    current = Path.cwd().resolve()

    for path in [current] + list(current.parents):
        if (path / "dataset_combined" / "X.npy").exists():
            return path

    raise FileNotFoundError(
        "Could not find project root. Make sure dataset_combined/X.npy exists "
        "inside your emotion-recognition-project folder."
    )


def check_required_file(path, description):
    """
    Checks if a required file exists.
    """
    if not path.exists():
        raise FileNotFoundError(f"Missing {description}: {path}")


def plot_training_curves(history, output_path):
    """
    Saves accuracy and loss training curves.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    acc = history.history.get("accuracy", [])
    val_acc = history.history.get("val_accuracy", [])
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])

    epochs_range = range(1, len(loss) + 1)

    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label="Training Accuracy")
    plt.plot(epochs_range, val_acc, label="Validation Accuracy")
    plt.title("CNN + BiLSTM + Attention Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Training Loss")
    plt.plot(epochs_range, val_loss, label="Validation Loss")
    plt.title("CNN + BiLSTM + Attention Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_confusion_matrix(cm, class_names, output_path):
    """
    Saves the confusion matrix as a figure.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Combined CNN + BiLSTM + Attention Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)

    threshold = cm.max() / 2.0

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text_color = "white" if cm[i, j] > threshold else "black"
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color=text_color
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


# ============================================================
# Custom Attention Layer
# ============================================================

class AttentionLayer(layers.Layer):
    """
    Simple trainable attention layer.

    Input shape:
        (batch_size, time_steps, features)

    Output shape:
        (batch_size, features)

    The layer learns which time steps are more important and creates
    one context vector from the full LSTM sequence output.
    """

    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
        self.score_dense = layers.Dense(1, activation="tanh")

    def call(self, inputs):
        # inputs shape: (batch, time_steps, features)
        scores = self.score_dense(inputs)

        # attention_weights shape: (batch, time_steps, 1)
        attention_weights = tf.nn.softmax(scores, axis=1)

        # weighted_sequence shape: (batch, time_steps, features)
        weighted_sequence = inputs * attention_weights

        # context_vector shape: (batch, features)
        context_vector = tf.reduce_sum(weighted_sequence, axis=1)

        return context_vector

    def get_config(self):
        config = super(AttentionLayer, self).get_config()
        return config


# ============================================================
# Model Architecture
# ============================================================

def build_cnn_bilstm_attention_model(input_shape, num_classes):
    """
    Builds the CNN + BiLSTM + Attention model.

    Input:
        (40, 94, 3)

    After CNN blocks:
        (5, 11, 128)

    Then converted to sequence:
        (11, 5 * 128) = (11, 640)

    The sequence length is 11, which represents the reduced time dimension.
    """

    inputs = layers.Input(shape=input_shape, name="input_mfcc_delta_delta2")

    # ----------------------------
    # CNN Block 1
    # ----------------------------
    x = layers.Conv2D(
        32,
        (3, 3),
        padding="same",
        activation="relu",
        name="conv_block1_conv"
    )(inputs)
    x = layers.BatchNormalization(name="conv_block1_bn")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="conv_block1_pool")(x)
    x = layers.Dropout(0.25, name="conv_block1_dropout")(x)

    # ----------------------------
    # CNN Block 2
    # ----------------------------
    x = layers.Conv2D(
        64,
        (3, 3),
        padding="same",
        activation="relu",
        name="conv_block2_conv"
    )(x)
    x = layers.BatchNormalization(name="conv_block2_bn")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="conv_block2_pool")(x)
    x = layers.Dropout(0.30, name="conv_block2_dropout")(x)

    # ----------------------------
    # CNN Block 3
    # ----------------------------
    x = layers.Conv2D(
        128,
        (3, 3),
        padding="same",
        activation="relu",
        name="conv_block3_conv"
    )(x)
    x = layers.BatchNormalization(name="conv_block3_bn")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="conv_block3_pool")(x)
    x = layers.Dropout(0.35, name="conv_block3_dropout")(x)

    # At this point, shape should be:
    # (None, 5, 11, 128)
    #
    # We want time to be the sequence dimension.
    # So we convert:
    # (None, 5, 11, 128) -> (None, 11, 5, 128) -> (None, 11, 640)

    x = layers.Permute((2, 1, 3), name="put_time_dimension_first")(x)
    x = layers.Reshape((11, 5 * 128), name="cnn_feature_map_to_sequence")(x)

    # ----------------------------
    # BiLSTM Block
    # ----------------------------
    x = layers.Bidirectional(
        layers.LSTM(128, return_sequences=True),
        name="bilstm_128"
    )(x)
    x = layers.Dropout(0.35, name="bilstm_128_dropout")(x)

    x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=True),
        name="bilstm_64"
    )(x)
    x = layers.Dropout(0.30, name="bilstm_64_dropout")(x)

    # ----------------------------
    # Attention Block
    # ----------------------------
    x = AttentionLayer(name="attention_layer")(x)

    # ----------------------------
    # Classifier
    # ----------------------------
    x = layers.Dense(128, activation="relu", name="dense_128")(x)
    x = layers.BatchNormalization(name="dense_128_bn")(x)
    x = layers.Dropout(0.40, name="dense_128_dropout")(x)

    x = layers.Dense(64, activation="relu", name="dense_64")(x)
    x = layers.Dropout(0.30, name="dense_64_dropout")(x)

    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        name="emotion_output"
    )(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="combined_cnn_bilstm_attention")

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ============================================================
# Main Script
# ============================================================

def main():
    print("=" * 80)
    print("Phase 12: Train CNN + BiLSTM + Attention on Combined Dataset")
    print("=" * 80)

    project_root = find_project_root()
    print(f"\nProject root found: {project_root}")

    dataset_combined_dir = project_root / "dataset_combined"
    models_combined_dir = project_root / "models_combined"
    figures_dir = project_root / "reports" / "figures"

    x_path = dataset_combined_dir / "X.npy"
    y_path = dataset_combined_dir / "y.npy"
    label_classes_path = dataset_combined_dir / "label_classes.npy"
    metadata_path = dataset_combined_dir / "combined_metadata.csv"

    mean_path = models_combined_dir / "mfcc_mean.npy"
    std_path = models_combined_dir / "mfcc_std.npy"

    model_path = models_combined_dir / "emotion_model_combined_cnn_bilstm_attention.h5"

    training_curves_path = figures_dir / "combined_cnn_bilstm_attention_training_curves.png"
    confusion_matrix_path = figures_dir / "combined_cnn_bilstm_attention_confusion_matrix.png"

    # Safety checks for files
    check_required_file(x_path, "combined feature file")
    check_required_file(y_path, "combined label file")
    check_required_file(label_classes_path, "combined label classes file")
    check_required_file(mean_path, "combined MFCC mean file")
    check_required_file(std_path, "combined MFCC std file")

    print("\nLoading combined dataset...")
    X = np.load(x_path)
    y = np.load(y_path)
    label_classes = np.load(label_classes_path, allow_pickle=True)

    y = np.asarray(y).squeeze()

    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"label_classes: {label_classes}")

    # Optional metadata reporting
    if metadata_path.exists():
        metadata = pd.read_csv(metadata_path)
        print(f"\ncombined_metadata.csv loaded successfully.")
        print(f"Metadata rows: {len(metadata)}")

        if "source_dataset" in metadata.columns:
            print("\nSource dataset distribution:")
            print(metadata["source_dataset"].value_counts())

        if "emotion" in metadata.columns:
            print("\nEmotion distribution from metadata:")
            print(metadata["emotion"].value_counts())
    else:
        print("\ncombined_metadata.csv not found. Continuing without metadata report.")

    # ========================================================
    # Dataset validation
    # ========================================================

    print("\nValidating dataset...")

    if X.ndim != 4:
        print("\nERROR: X must be 4D.")
        print(f"Current X shape: {X.shape}")
        sys.exit(1)

    if X.shape[1:] != EXPECTED_FEATURE_SHAPE:
        print("\nERROR: Incorrect feature shape.")
        print(f"Expected per-sample shape: {EXPECTED_FEATURE_SHAPE}")
        print(f"Current per-sample shape: {X.shape[1:]}")
        print("\nDo NOT reshape to (40, 94, 1).")
        print("Do NOT use 60 MFCCs.")
        print("Do NOT use 4-second audio.")
        sys.exit(1)

    if len(X) != len(y):
        print("\nERROR: X and y have different numbers of samples.")
        print(f"X samples: {len(X)}")
        print(f"y samples: {len(y)}")
        sys.exit(1)

    if len(label_classes) != NUM_CLASSES:
        print("\nERROR: Number of label classes is not 8.")
        print(f"Current number of label classes: {len(label_classes)}")
        sys.exit(1)

    unique_labels = np.unique(y)

    if not np.array_equal(unique_labels, np.arange(NUM_CLASSES)):
        print("\nERROR: Labels must be exactly 0 to 7.")
        print(f"Current unique labels: {unique_labels}")
        sys.exit(1)

    print("Dataset validation passed.")
    print(f"Correct model input shape: (None, {X.shape[1]}, {X.shape[2]}, {X.shape[3]})")

    # ========================================================
    # Load existing normalization files
    # ========================================================

    print("\nLoading saved combined normalization files...")
    mfcc_mean = np.load(mean_path)
    mfcc_std = np.load(std_path)

    print(f"mfcc_mean shape: {mfcc_mean.shape}")
    print(f"mfcc_std shape: {mfcc_std.shape}")

    print("\nApplying saved normalization...")
    X = X.astype("float32")
    X = (X - mfcc_mean) / (mfcc_std + 1e-8)
    X = X.astype("float32")

    print("Normalization complete.")
    print(f"Normalized X dtype: {X.dtype}")
    print(f"Normalized X shape: {X.shape}")

    # ========================================================
    # Train / Validation / Test split
    # ========================================================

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
        test_size=VALIDATION_SIZE_FROM_TRAIN,
        random_state=SEED,
        stratify=y_train_full
    )

    print(f"Training set shape:   {X_train.shape}")
    print(f"Validation set shape: {X_val.shape}")
    print(f"Test set shape:       {X_test.shape}")

    print("\nTraining label distribution:")
    print(pd.Series(y_train).value_counts().sort_index())

    print("\nValidation label distribution:")
    print(pd.Series(y_val).value_counts().sort_index())

    print("\nTest label distribution:")
    print(pd.Series(y_test).value_counts().sort_index())

    # ========================================================
    # Class weights
    # ========================================================

    print("\nComputing class weights because the combined dataset is imbalanced...")

    class_weights_array = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(NUM_CLASSES),
        y=y_train
    )

    class_weights = {
        class_index: float(weight)
        for class_index, weight in enumerate(class_weights_array)
    }

    print("\nClass weights:")
    for class_index, weight in class_weights.items():
        class_name = str(label_classes[class_index])
        print(f"{class_index} ({class_name}): {weight:.4f}")

    # ========================================================
    # Build model
    # ========================================================

    print("\nBuilding CNN + BiLSTM + Attention model...")

    model = build_cnn_bilstm_attention_model(
        input_shape=EXPECTED_FEATURE_SHAPE,
        num_classes=NUM_CLASSES
    )

    model.summary()

    # ========================================================
    # Callbacks
    # ========================================================

    models_combined_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=15,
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
            filepath=model_path,
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=False,
            verbose=1
        )
    ]

    print("\nCallbacks:")
    print("- EarlyStopping monitors val_loss with patience 15.")
    print("- ReduceLROnPlateau monitors val_loss with patience 6.")
    print("- ModelCheckpoint saves only the best model based on val_loss.")
    print("\nReason for monitoring val_loss:")
    print("val_loss shows whether the model is generalizing well, not just memorizing the training data.")

    # ========================================================
    # Training
    # ========================================================

    print("\nStarting training...")
    print(f"Epochs: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )

    print("\nTraining finished.")

    # ========================================================
    # Save training curves
    # ========================================================

    print(f"\nSaving training curves to: {training_curves_path}")
    plot_training_curves(history, training_curves_path)

    # ========================================================
    # Load best saved model
    # ========================================================

    print(f"\nLoading best saved model from: {model_path}")

    best_model = tf.keras.models.load_model(
        model_path,
        custom_objects={"AttentionLayer": AttentionLayer}
    )

    # ========================================================
    # Evaluation
    # ========================================================

    print("\nEvaluating on test set...")

    test_loss, test_accuracy = best_model.evaluate(X_test, y_test, verbose=0)

    y_prob = best_model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")

    accuracy_percent = accuracy * 100
    macro_f1_percent = macro_f1 * 100
    weighted_f1_percent = weighted_f1 * 100

    class_names = [str(label) for label in label_classes]

    print("\n" + "=" * 80)
    print("PHASE 12 TEST RESULTS")
    print("=" * 80)

    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {accuracy_percent:.2f}%")
    print(f"Macro F1-score: {macro_f1_percent:.2f}%")
    print(f"Weighted F1-score: {weighted_f1_percent:.2f}%")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=np.arange(NUM_CLASSES),
            target_names=class_names,
            zero_division=0
        )
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=np.arange(NUM_CLASSES)
    )

    print("\nConfusion Matrix:")
    print(cm)

    print(f"\nSaving confusion matrix figure to: {confusion_matrix_path}")
    plot_confusion_matrix(cm, class_names, confusion_matrix_path)

    # ========================================================
    # Comparison against previous results
    # ========================================================

    print("\n" + "=" * 80)
    print("COMPARISON WITH PREVIOUS PHASES")
    print("=" * 80)

    print("\nOriginal RAVDESS-only CNN baseline:")
    print(f"- Accuracy: {RAVDESS_CNN_ACCURACY:.2f}%")
    print(f"- Macro F1-score: {RAVDESS_CNN_MACRO_F1:.2f}%")

    print("\nFailed RAVDESS-only CNN + BiLSTM + Attention:")
    print(f"- Accuracy: {FAILED_RAVDESS_ATTENTION_ACCURACY:.2f}%")
    print(f"- Macro F1-score: {FAILED_RAVDESS_ATTENTION_MACRO_F1:.2f}%")

    print("\nPhase 11 Combined CNN Baseline:")
    print(f"- Accuracy: {PHASE11_BASELINE_ACCURACY:.2f}%")
    print(f"- Macro F1-score: {PHASE11_BASELINE_MACRO_F1:.2f}%")
    print(f"- Weighted F1-score: {PHASE11_BASELINE_WEIGHTED_F1:.2f}%")

    print("\nPhase 12 Combined CNN + BiLSTM + Attention:")
    print(f"- Accuracy: {accuracy_percent:.2f}%")
    print(f"- Macro F1-score: {macro_f1_percent:.2f}%")
    print(f"- Weighted F1-score: {weighted_f1_percent:.2f}%")

    accuracy_diff = accuracy_percent - PHASE11_BASELINE_ACCURACY
    macro_f1_diff = macro_f1_percent - PHASE11_BASELINE_MACRO_F1
    weighted_f1_diff = weighted_f1_percent - PHASE11_BASELINE_WEIGHTED_F1

    print("\nDifference compared with Phase 11 Combined CNN Baseline:")
    print(f"- Accuracy difference: {accuracy_diff:+.2f}%")
    print(f"- Macro F1-score difference: {macro_f1_diff:+.2f}%")
    print(f"- Weighted F1-score difference: {weighted_f1_diff:+.2f}%")

    print("\n" + "=" * 80)
    print("PHASE 12 CONCLUSION")
    print("=" * 80)

    if macro_f1_percent > PHASE11_BASELINE_MACRO_F1 and accuracy_percent > PHASE11_BASELINE_ACCURACY:
        print("Phase 12 is successful.")
        print("Both accuracy and macro F1-score improved compared with Phase 11.")
    elif macro_f1_percent > PHASE11_BASELINE_MACRO_F1:
        print("Phase 12 improved in the most important metric: macro F1-score.")
        print("This is useful because the combined dataset is imbalanced.")
    elif accuracy_percent > PHASE11_BASELINE_ACCURACY and macro_f1_percent <= PHASE11_BASELINE_MACRO_F1:
        print("Phase 12 improved accuracy, but not macro F1-score.")
        print("Because the dataset is imbalanced, this is not clearly better than Phase 11.")
    else:
        print("Phase 12 did not improve compared with the Phase 11 combined CNN baseline.")
        print("Next step should be tuning the architecture or training settings.")

    print("\nImportant files saved:")
    print(f"- Best Phase 12 model: {model_path}")
    print(f"- Training curves: {training_curves_path}")
    print(f"- Confusion matrix figure: {confusion_matrix_path}")

    print("\nSafety check:")
    print("This script saved only the Phase 12 model.")
    print("It did NOT overwrite:")
    print("- models/emotion_model.h5")
    print("- models/emotion_model_cnn_baseline.h5")
    print("- models_combined/emotion_model_combined_cnn_baseline.h5")


if __name__ == "__main__":
    main()