"""
Step 5: CNN Model Training for Speech Emotion Recognition

Project:
Real-Time Speech Emotion Recognition Using MFCC Feature Extraction and Deep Learning

This script:
1. Loads extracted MFCC features and labels.
2. Prepares CNN input shape.
3. Splits data into train, validation, and test sets.
4. Standardizes MFCC features using training data only.
5. Builds and trains a CNN model.
6. Saves the trained model.
7. Saves test data for later formal evaluation.
8. Saves training history and training plots.
9. Verifies that saved files exist and the model can be loaded again.

Run from the project root:

    python src/train_model.py
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import Flatten
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    BatchNormalization,
    MaxPooling2D,
    Dropout,
    GlobalAveragePooling2D,
    Dense
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau


# ============================================================
# Reproducibility
# ============================================================

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

# ============================================================
# Data augmentation settings
# ============================================================

AUGMENT_TRAINING_DATA = True

# 2 means:
# for every original training sample, create 2 augmented copies.
# Example: 1008 original training samples -> 3024 total training samples.
AUGMENTATIONS_PER_SAMPLE = 2

AUGMENT_NOISE_LEVEL = 0.01
AUGMENT_MAX_TIME_SHIFT = 6
AUGMENT_MAX_TIME_MASK = 8
AUGMENT_MAX_FREQ_MASK = 4


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"

X_PATH = DATASET_DIR / "X_mfcc_3channel.npy"
Y_PATH = DATASET_DIR / "y_labels.npy"
LABEL_CLASSES_PATH = DATASET_DIR / "label_classes.npy"

MODEL_PATH = MODELS_DIR / "emotion_model.h5"

X_TEST_PATH = DATASET_DIR / "X_test.npy"
Y_TEST_PATH = DATASET_DIR / "y_test.npy"

HISTORY_PATH = MODELS_DIR / "training_history.csv"
ACCURACY_PLOT_PATH = MODELS_DIR / "training_accuracy.png"
LOSS_PLOT_PATH = MODELS_DIR / "training_loss.png"

MFCC_MEAN_PATH = MODELS_DIR / "mfcc_mean.npy"
MFCC_STD_PATH = MODELS_DIR / "mfcc_std.npy"


# ============================================================
# Helper functions
# ============================================================

def print_header(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def check_file_exists(path):
    if not path.exists():
        print(f"ERROR: Missing file: {path}")
        print("Please make sure Step 4 was completed successfully before running Step 5.")
        sys.exit(1)


def print_class_distribution(y, label_classes, title):
    print(f"\n{title}")
    print("-" * len(title))

    unique_labels, counts = np.unique(y, return_counts=True)

    for label, count in zip(unique_labels, counts):
        label_index = int(label)

        if 0 <= label_index < len(label_classes):
            label_name = label_classes[label_index]
        else:
            label_name = f"Unknown label {label_index}"

        print(f"{label_index}: {label_name:<12} -> {count} samples")

def time_shift_feature_map(feature_map, max_shift, rng):
    """
    Shifts the feature map slightly along the time axis.

    Input shape:
        (40, 94, 3)

    Axis meaning:
        0 = MFCC coefficients
        1 = time frames
        2 = channels
    """

    shift = rng.integers(-max_shift, max_shift + 1)

    if shift == 0:
        return feature_map.copy()

    shifted = np.zeros_like(feature_map)

    if shift > 0:
        shifted[:, shift:, :] = feature_map[:, :-shift, :]
    else:
        shifted[:, :shift, :] = feature_map[:, -shift:, :]

    return shifted


def time_mask_feature_map(feature_map, max_mask_width, rng):
    """
    Randomly hides a small time region.
    This forces the CNN to not depend on only one small time part.
    """

    augmented = feature_map.copy()
    total_time_steps = augmented.shape[1]

    mask_width = rng.integers(1, max_mask_width + 1)

    if mask_width >= total_time_steps:
        return augmented

    start = rng.integers(0, total_time_steps - mask_width)

    # Since features are standardized, 0 means approximately average value.
    augmented[:, start:start + mask_width, :] = 0.0

    return augmented


def frequency_mask_feature_map(feature_map, max_mask_width, rng):
    """
    Randomly hides a small MFCC coefficient region.
    This is similar to frequency masking in spectrogram augmentation.
    """

    augmented = feature_map.copy()
    total_coefficients = augmented.shape[0]

    mask_width = rng.integers(1, max_mask_width + 1)

    if mask_width >= total_coefficients:
        return augmented

    start = rng.integers(0, total_coefficients - mask_width)

    # Since features are standardized, 0 means approximately average value.
    augmented[start:start + mask_width, :, :] = 0.0

    return augmented


def add_noise_feature_map(feature_map, noise_level, rng):
    """
    Adds small random noise to the standardized feature map.
    """

    noise = rng.normal(
        loc=0.0,
        scale=noise_level,
        size=feature_map.shape
    )

    augmented = feature_map + noise

    return augmented


def augment_one_feature_map(feature_map, rng):
    """
    Applies a random combination of safe augmentations.
    """

    augmented = feature_map.copy()

    if rng.random() < 0.70:
        augmented = add_noise_feature_map(
            augmented,
            noise_level=AUGMENT_NOISE_LEVEL,
            rng=rng
        )

    if rng.random() < 0.70:
        augmented = time_shift_feature_map(
            augmented,
            max_shift=AUGMENT_MAX_TIME_SHIFT,
            rng=rng
        )

    if rng.random() < 0.50:
        augmented = time_mask_feature_map(
            augmented,
            max_mask_width=AUGMENT_MAX_TIME_MASK,
            rng=rng
        )

    if rng.random() < 0.50:
        augmented = frequency_mask_feature_map(
            augmented,
            max_mask_width=AUGMENT_MAX_FREQ_MASK,
            rng=rng
        )

    # Prevent extreme values after augmentation.
    augmented = np.clip(augmented, -5.0, 5.0)

    return augmented.astype(np.float32)


def augment_training_features(X_train, y_train, augmentations_per_sample):
    """
    Creates augmented copies of the training set only.

    Important:
    - Validation data is not augmented.
    - Test data is not augmented.
    - This avoids data leakage.
    """

    print_header("Applying Training-Only Data Augmentation")

    rng = np.random.default_rng(RANDOM_STATE)

    augmented_features = [X_train.astype(np.float32)]
    augmented_labels = [y_train]

    print(f"Original training samples: {X_train.shape[0]}")
    print(f"Augmentations per sample: {augmentations_per_sample}")

    for augmentation_round in range(augmentations_per_sample):
        print(f"Creating augmentation round {augmentation_round + 1}/{augmentations_per_sample}...")

        X_augmented_round = np.empty_like(X_train, dtype=np.float32)

        for i in range(X_train.shape[0]):
            X_augmented_round[i] = augment_one_feature_map(X_train[i], rng)

        augmented_features.append(X_augmented_round)
        augmented_labels.append(y_train.copy())

    X_train_augmented = np.concatenate(augmented_features, axis=0)
    y_train_augmented = np.concatenate(augmented_labels, axis=0)

    print(f"Augmented training X shape: {X_train_augmented.shape}")
    print(f"Augmented training y shape: {y_train_augmented.shape}")

    return X_train_augmented, y_train_augmented


def build_cnn_model(input_shape, num_classes):
    """
    Builds a CNN model suitable for MFCC input.

    Input shape example:
        (40, 94, 1)

    Output:
        8 emotion probabilities
    """

    model = Sequential([
        Input(shape=input_shape),

        Conv2D(32, kernel_size=(3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        Conv2D(64, kernel_size=(3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.30),

        Conv2D(128, kernel_size=(3, 3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.35),

        Flatten(),

        Dense(128, activation="relu"),
        BatchNormalization(),
        Dropout(0.40),

        Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def save_training_plots(history_df):
    """
    Saves accuracy and loss plots from the training history.
    """

    # Accuracy plot
    plt.figure(figsize=(8, 5))
    plt.plot(history_df["accuracy"], label="Training Accuracy")
    plt.plot(history_df["val_accuracy"], label="Validation Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(ACCURACY_PLOT_PATH)
    plt.close()

    # Loss plot
    plt.figure(figsize=(8, 5))
    plt.plot(history_df["loss"], label="Training Loss")
    plt.plot(history_df["val_loss"], label="Validation Loss")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(LOSS_PLOT_PATH)
    plt.close()


def verify_saved_outputs():
    """
    Verifies that the important files were saved correctly.
    """

    print_header("Verification After Training")

    files_to_check = [
        MODEL_PATH,
        X_TEST_PATH,
        Y_TEST_PATH,
        HISTORY_PATH,
        ACCURACY_PLOT_PATH,
        LOSS_PLOT_PATH,
        MFCC_MEAN_PATH,
        MFCC_STD_PATH
    ]

    all_ok = True

    for file_path in files_to_check:
        if file_path.exists():
            print(f"FOUND: {file_path}")
        else:
            print(f"MISSING: {file_path}")
            all_ok = False

    print("\nChecking if the trained model can be loaded again...")

    try:
        loaded_model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        print("Model loaded successfully.")
        print(f"Loaded model input shape: {loaded_model.input_shape}")
        print(f"Loaded model output shape: {loaded_model.output_shape}")
    except Exception as error:
        print("ERROR: Model could not be loaded.")
        print(error)
        all_ok = False

    print("\nChecking saved test data shapes...")

    try:
        X_test_loaded = np.load(X_TEST_PATH)
        y_test_loaded = np.load(Y_TEST_PATH)

        print(f"X_test shape: {X_test_loaded.shape}")
        print(f"y_test shape: {y_test_loaded.shape}")

        if X_test_loaded.ndim == 4:
            print("X_test is ready for CNN evaluation.")
        else:
            print("WARNING: X_test does not have 4 dimensions.")
            all_ok = False

    except Exception as error:
        print("ERROR: Could not load saved test data.")
        print(error)
        all_ok = False

    if all_ok:
        print("\nAll Step 5 files were saved and verified successfully.")
    else:
        print("\nSome verification checks failed. Please review the messages above.")


# ============================================================
# Main training process
# ============================================================

def main():
    print_header("Step 5: CNN Model Training Using MFCC Features")

    # Create required output folder
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------
    # 1. Check required input files
    # ------------------------------------------------------------

    print("\nChecking required Step 4 files...")

    check_file_exists(X_PATH)
    check_file_exists(Y_PATH)
    check_file_exists(LABEL_CLASSES_PATH)

    print("All required Step 4 files were found.")

    # ------------------------------------------------------------
    # 2. Load data
    # ------------------------------------------------------------

    print_header("Loading MFCC Features and Labels")

    X = np.load(X_PATH)
    y = np.load(Y_PATH)
    label_classes = np.load(LABEL_CLASSES_PATH, allow_pickle=True)

    y = np.asarray(y).squeeze()

    print(f"Loaded X shape: {X.shape}")
    print(f"Loaded y shape: {y.shape}")
    print(f"Loaded label classes: {label_classes}")

    if X.ndim != 4:
        print("\nERROR: X should have shape (samples, 40, 94, 3).")
        print(f"Current X shape: {X.shape}")
        sys.exit(1)

    if X.shape[1:] != (40, 94, 3):
        print("\nERROR: Expected feature shape per sample is (40, 94, 3).")
        print(f"Current feature shape per sample: {X.shape[1:]}")
        print("You are probably loading the 4-second feature file or a different feature version.")
        sys.exit(1)

    if y.ndim != 1:
        print("\nERROR: y should have shape (samples,).")
        print(f"Current y shape: {y.shape}")
        sys.exit(1)

    if X.shape[0] != y.shape[0]:
        print("\nERROR: Number of X samples and y labels does not match.")
        print(f"X samples: {X.shape[0]}")
        print(f"y labels: {y.shape[0]}")
        sys.exit(1)

    num_classes = len(label_classes)

    print(f"\nNumber of samples: {X.shape[0]}")
    print(f"MFCC feature shape per sample: {X.shape[1:]}")
    print(f"Number of emotion classes: {num_classes}")

    print_class_distribution(y, label_classes, "Full Dataset Class Distribution")

    # ------------------------------------------------------------
    # 3. Train / validation / test split
    # ------------------------------------------------------------

    print_header("Splitting Data Into Train, Validation, and Test Sets")

    # First split:
    # 85% temporary training data
    # 15% test data
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Second split:
    # From the 85%, create validation set.
    # 0.1765 of 85% is approximately 15% of the full dataset.
    validation_ratio_from_train_val = 0.15 / 0.85

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=validation_ratio_from_train_val,
        random_state=RANDOM_STATE,
        stratify=y_train_val
    )

    print(f"X_train shape before CNN channel: {X_train.shape}")
    print(f"X_val shape before CNN channel:   {X_val.shape}")
    print(f"X_test shape before CNN channel:  {X_test.shape}")

    print(f"y_train shape: {y_train.shape}")
    print(f"y_val shape:   {y_val.shape}")
    print(f"y_test shape:  {y_test.shape}")

    print_class_distribution(y_train, label_classes, "Training Set Class Distribution")
    print_class_distribution(y_val, label_classes, "Validation Set Class Distribution")
    print_class_distribution(y_test, label_classes, "Test Set Class Distribution")

# from here
    # # Compute class weights for imbalanced classes
    # class_weights_array = compute_class_weight(
    #     class_weight="balanced",
    #     classes=np.unique(y_train),
    #     y=y_train
    # )

    # class_weights = {
    #     int(class_label): float(weight)
    #     for class_label, weight in zip(np.unique(y_train), class_weights_array)
    # }

    # print("\nClass weights:")
    # print(class_weights)
    #to here

    # ------------------------------------------------------------
    # 4. Standardize MFCC features
    # ------------------------------------------------------------

    print_header("Standardizing MFCC Features")

    print("Computing mean and standard deviation using training data only...")

    mfcc_mean = np.mean(X_train)
    mfcc_std = np.std(X_train)

    if mfcc_std == 0:
        print("ERROR: Standard deviation is zero. Cannot standardize features.")
        sys.exit(1)

    X_train = (X_train - mfcc_mean) / mfcc_std
    X_val = (X_val - mfcc_mean) / mfcc_std
    X_test = (X_test - mfcc_mean) / mfcc_std

    np.save(MFCC_MEAN_PATH, np.array([mfcc_mean]))
    np.save(MFCC_STD_PATH, np.array([mfcc_std]))

    print(f"MFCC mean saved to: {MFCC_MEAN_PATH}")
    print(f"MFCC std saved to:  {MFCC_STD_PATH}")

    # ------------------------------------------------------------
    # 4.5 Training-only data augmentation
    # ------------------------------------------------------------

    if AUGMENT_TRAINING_DATA:
        X_train, y_train = augment_training_features(
            X_train=X_train,
            y_train=y_train,
            augmentations_per_sample=AUGMENTATIONS_PER_SAMPLE
        )

        print_class_distribution(
            y_train,
            label_classes,
            "Training Set Class Distribution After Augmentation"
        )
    else:
        print("\nData augmentation is disabled.")

    # Compute class weights after augmentation
    class_weights_array = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train
    )

    class_weights = {
        int(class_label): float(weight)
        for class_label, weight in zip(np.unique(y_train), class_weights_array)
    }

    print("\nClass weights:")
    print(class_weights)

    # ------------------------------------------------------------
    # 5. Prepare CNN input shape
    # ------------------------------------------------------------

    print_header("Preparing CNN Input Shape")

    print(f"X_train CNN shape: {X_train.shape}")
    print(f"X_val CNN shape:   {X_val.shape}")
    print(f"X_test CNN shape:  {X_test.shape}")

    input_shape = X_train.shape[1:]

    if input_shape != (40, 94, 3):
        print("\nERROR: Expected CNN input shape is (40, 94, 3).")
        print(f"Current input shape is: {input_shape}")
        print("You are probably using the wrong feature file.")
        sys.exit(1)

    # ------------------------------------------------------------
    # 6. Save test data for Step 6 evaluation
    # ------------------------------------------------------------

    print_header("Saving Test Data for Later Evaluation")

    np.save(X_TEST_PATH, X_test)
    np.save(Y_TEST_PATH, y_test)

    print(f"Saved X_test to: {X_TEST_PATH}")
    print(f"Saved y_test to: {Y_TEST_PATH}")
    print("Note: X_test is saved in standardized CNN-ready shape.")

    # ------------------------------------------------------------
    # 7. Build CNN model
    # ------------------------------------------------------------

    print_header("Building CNN Model")

    model = build_cnn_model(input_shape=input_shape, num_classes=num_classes)

    print("\nModel Summary:")
    model.summary()

    # ------------------------------------------------------------
    # 8. Training callbacks
    # ------------------------------------------------------------

    print_header("Preparing Training Callbacks")

    early_stopping = EarlyStopping(
        monitor="val_accuracy",
        patience=15,
        restore_best_weights=True,
        mode="max",
        verbose=1
    )

    model_checkpoint = ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1
    )

    callbacks = [
        early_stopping,
        model_checkpoint,
        reduce_lr
    ]

    # ------------------------------------------------------------
    # 9. Train CNN model
    # ------------------------------------------------------------

    print_header("Training CNN Model")

    EPOCHS = 50
    BATCH_SIZE = 32
    
    print(f"Epochs: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print("Training started...")

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )

    print("\nTraining completed.")

    # Save final model again.
    # Because EarlyStopping uses restore_best_weights=True,
    # this saves the best restored version of the model.
    model.save(MODEL_PATH)
    print(f"\nTrained model saved to: {MODEL_PATH}")

    # ------------------------------------------------------------
    # 10. Save training history
    # ------------------------------------------------------------

    print_header("Saving Training History")

    history_df = pd.DataFrame(history.history)
    history_df.to_csv(HISTORY_PATH, index=False)
    best_val_accuracy_epoch = history_df["val_accuracy"].idxmax() + 1
    best_val_loss_epoch = history_df["val_loss"].idxmin() + 1

    print(f"Training history saved to: {HISTORY_PATH}")

    # ------------------------------------------------------------
    # 11. Save accuracy and loss plots
    # ------------------------------------------------------------

    print_header("Saving Training Plots")

    save_training_plots(history_df)

    print(f"Training accuracy plot saved to: {ACCURACY_PLOT_PATH}")
    print(f"Training loss plot saved to:     {LOSS_PLOT_PATH}")

    # ------------------------------------------------------------
    # 12. Print final training summary
    # ------------------------------------------------------------

    print_header("Final Training Summary")

    final_train_accuracy = history_df["accuracy"].iloc[-1]
    final_val_accuracy = history_df["val_accuracy"].iloc[-1]

    best_val_accuracy = history_df["val_accuracy"].max()
    best_val_loss = history_df["val_loss"].min()

    print(f"Final training accuracy:   {final_train_accuracy:.4f}")
    print(f"Final validation accuracy: {final_val_accuracy:.4f}")
    print(f"Best validation accuracy:  {best_val_accuracy:.4f}")
    print(f"Best validation loss:      {best_val_loss:.4f}")

    print("\nSaved files:")
    print(f"Model:              {MODEL_PATH}")
    print(f"X_test:             {X_TEST_PATH}")
    print(f"y_test:             {Y_TEST_PATH}")
    print(f"Training history:   {HISTORY_PATH}")
    print(f"Accuracy plot:      {ACCURACY_PLOT_PATH}")
    print(f"Loss plot:          {LOSS_PLOT_PATH}")
    print(f"MFCC mean:          {MFCC_MEAN_PATH}")
    print(f"MFCC std:           {MFCC_STD_PATH}")
    print(f"Best validation accuracy epoch: {best_val_accuracy_epoch}")
    print(f"Best validation loss epoch:     {best_val_loss_epoch}")

    # ------------------------------------------------------------
    # 13. Verification
    # ------------------------------------------------------------

    verify_saved_outputs()

    print_header("Step 5 Completed Successfully")
    print("CNN training is complete.")
    print("You are now ready for Step 6: formal model evaluation.")


if __name__ == "__main__":
    main()