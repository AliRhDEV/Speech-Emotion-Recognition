"""
Step 6: Formal Model Evaluation

Project:
Real-Time Speech Emotion Recognition Using MFCC Feature Extraction and Deep Learning

This script evaluates the final trained CNN model using the clean saved test set.

Final selected setup:
- Feature file used during training: dataset/X_mfcc_3channel.npy
- Test file used during evaluation: dataset/X_test.npy
- Feature shape per sample: (40, 94, 3)
- Channels:
    1. MFCC
    2. Delta MFCC
    3. Delta-Delta MFCC
- Number of emotion classes: 8

Important:
- X_test.npy is already standardized and CNN-ready.
- Do NOT add another channel dimension.
- Evaluation must be done only on the clean test set.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODELS_DIR / "emotion_model.h5"
X_TEST_PATH = DATASET_DIR / "X_test.npy"
Y_TEST_PATH = DATASET_DIR / "y_test.npy"
LABEL_CLASSES_PATH = DATASET_DIR / "label_classes.npy"

EVALUATION_RESULTS_PATH = MODELS_DIR / "evaluation_results.txt"
CLASSIFICATION_REPORT_CSV_PATH = MODELS_DIR / "classification_report.csv"
CONFUSION_MATRIX_IMAGE_PATH = MODELS_DIR / "confusion_matrix.png"
CONFUSION_MATRIX_CSV_PATH = MODELS_DIR / "confusion_matrix.csv"
TEST_PREDICTIONS_CSV_PATH = MODELS_DIR / "test_predictions.csv"


# ============================================================
# Expected final setup
# ============================================================

EXPECTED_FEATURE_SHAPE = (40, 94, 3)
EXPECTED_NUM_CLASSES = 8

EXPECTED_CLASS_NAMES = [
    "Neutral",
    "Calm",
    "Happy",
    "Sad",
    "Angry",
    "Fearful",
    "Disgust",
    "Surprised",
]


# ============================================================
# Helper functions
# ============================================================

def check_file_exists(file_path: Path, description: str) -> None:
    """
    Checks that a required file exists before loading it.
    """
    if not file_path.exists():
        raise FileNotFoundError(
            f"\nERROR: {description} was not found.\n"
            f"Expected path:\n{file_path}\n"
        )


def validate_loaded_data(X_test, y_test, label_classes) -> None:
    """
    Validates that the loaded test data matches the final Step 4 and Step 5 setup.
    """

    print("\nChecking loaded data shapes...")
    print("-" * 60)
    print(f"Expected X_test shape: (samples, 40, 94, 3)")
    print(f"Actual X_test shape:   {X_test.shape}")
    print(f"Expected y_test shape: (samples,)")
    print(f"Actual y_test shape:   {y_test.shape}")
    print(f"Expected label classes: {EXPECTED_NUM_CLASSES}")
    print(f"Actual label classes:   {len(label_classes)}")

    if X_test.ndim != 4:
        raise ValueError(
            f"\nERROR: X_test must be 4D.\n"
            f"Expected shape: (samples, 40, 94, 3)\n"
            f"Actual shape:   {X_test.shape}\n\n"
            f"Do not add a channel dimension here. "
            f"The final data should already be 4D."
        )

    if X_test.shape[1:] != EXPECTED_FEATURE_SHAPE:
        raise ValueError(
            f"\nERROR: X_test feature shape does not match the final selected setup.\n"
            f"Expected feature shape per sample: {EXPECTED_FEATURE_SHAPE}\n"
            f"Actual feature shape per sample:   {X_test.shape[1:]}\n\n"
            f"Make sure you are evaluating the model trained on "
            f"the 3-second, 40-MFCC, 3-channel features."
        )

    if y_test.ndim != 1:
        raise ValueError(
            f"\nERROR: y_test must be 1D class labels.\n"
            f"Expected shape: (samples,)\n"
            f"Actual shape:   {y_test.shape}"
        )

    if len(X_test) != len(y_test):
        raise ValueError(
            f"\nERROR: X_test and y_test have different numbers of samples.\n"
            f"X_test samples: {len(X_test)}\n"
            f"y_test samples: {len(y_test)}"
        )

    if len(label_classes) != EXPECTED_NUM_CLASSES:
        raise ValueError(
            f"\nERROR: Expected {EXPECTED_NUM_CLASSES} emotion classes, "
            f"but found {len(label_classes)}."
        )

    print("\nData shape validation passed successfully.")


def validate_model_shape(model) -> None:
    """
    Validates that the loaded model matches the expected CNN input and output shapes.
    """

    print("\nChecking model shapes...")
    print("-" * 60)
    print(f"Expected model input shape:  (None, 40, 94, 3)")
    print(f"Actual model input shape:    {model.input_shape}")
    print(f"Expected model output shape: (None, 8)")
    print(f"Actual model output shape:   {model.output_shape}")

    model_input_shape = model.input_shape
    model_output_shape = model.output_shape

    if model_input_shape[1:] != EXPECTED_FEATURE_SHAPE:
        raise ValueError(
            f"\nERROR: Model input shape does not match the final selected setup.\n"
            f"Expected model input shape: (None, 40, 94, 3)\n"
            f"Actual model input shape:   {model_input_shape}"
        )

    if model_output_shape[-1] != EXPECTED_NUM_CLASSES:
        raise ValueError(
            f"\nERROR: Model output class count is incorrect.\n"
            f"Expected output classes: {EXPECTED_NUM_CLASSES}\n"
            f"Actual output classes:   {model_output_shape[-1]}"
        )

    print("\nModel shape validation passed successfully.")


def save_confusion_matrix_plot(cm, class_names, output_path: Path) -> None:
    """
    Creates and saves a readable confusion matrix image using matplotlib.
    """

    fig, ax = plt.subplots(figsize=(10, 8))

    image = ax.imshow(cm)
    fig.colorbar(image, ax=ax)

    ax.set_title("Confusion Matrix - CNN Speech Emotion Recognition")
    ax.set_xlabel("Predicted Emotion")
    ax.set_ylabel("True Emotion")

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))

    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)

    plt.setp(
        ax.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor"
    )

    # Write the number of samples inside each cell
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center"
            )

    fig.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Main evaluation
# ============================================================

def main():
    print("=" * 70)
    print("Step 6: Formal Model Evaluation")
    print("=" * 70)

    # --------------------------------------------------------
    # Check required files
    # --------------------------------------------------------

    print("\nChecking required files...")

    check_file_exists(MODEL_PATH, "Trained CNN model")
    check_file_exists(X_TEST_PATH, "Test features file X_test.npy")
    check_file_exists(Y_TEST_PATH, "Test labels file y_test.npy")
    check_file_exists(LABEL_CLASSES_PATH, "Label classes file label_classes.npy")

    print("All required files were found successfully.")

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print("\nLoading trained model...")

    model = load_model(MODEL_PATH, compile=False)

    # Compile only for evaluation.
    # This does not retrain the model or change the learned weights.
    model.compile(
        optimizer=Adam(learning_rate=0.0003),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("Model loaded successfully.")
    print(f"Model path: {MODEL_PATH}")

    # --------------------------------------------------------
    # Load test data
    # --------------------------------------------------------

    print("\nLoading test data...")

    X_test = np.load(X_TEST_PATH)
    y_test = np.load(Y_TEST_PATH)
    label_classes = np.load(LABEL_CLASSES_PATH, allow_pickle=True)

    print("Test data loaded successfully.")
    print(f"X_test path: {X_TEST_PATH}")
    print(f"y_test path: {Y_TEST_PATH}")
    print(f"label_classes path: {LABEL_CLASSES_PATH}")

    # Convert label classes to normal strings
    label_classes = [str(label) for label in label_classes]

    # --------------------------------------------------------
    # Validate shapes
    # --------------------------------------------------------

    validate_loaded_data(X_test, y_test, label_classes)
    validate_model_shape(model)

    print("\nEmotion classes:")
    for index, emotion in enumerate(label_classes):
        print(f"{index}: {emotion}")

    # --------------------------------------------------------
    # Evaluate model on test set
    # --------------------------------------------------------

    print("\nEvaluating model on the clean test set...")
    print("-" * 60)

    test_loss, test_accuracy_from_model = model.evaluate(
        X_test,
        y_test,
        verbose=1
    )

    print("\nModel evaluation completed.")
    print(f"Test loss:     {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy_from_model:.4f}")

    # --------------------------------------------------------
    # Generate predictions
    # --------------------------------------------------------

    print("\nGenerating predictions...")

    y_pred_probabilities = model.predict(X_test)
    y_pred = np.argmax(y_pred_probabilities, axis=1)

    print(f"Prediction probabilities shape: {y_pred_probabilities.shape}")
    print(f"Predicted labels shape:         {y_pred.shape}")

    # --------------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(y_test, y_pred)

    precision_macro = precision_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall_macro = recall_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    f1_macro = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    precision_weighted = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall_weighted = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1_weighted = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    print("\nFinal Evaluation Metrics")
    print("=" * 70)
    print(f"Test loss:           {test_loss:.4f}")
    print(f"Test accuracy:       {test_accuracy_from_model:.4f}")
    print(f"Accuracy score:      {accuracy:.4f}")
    print(f"Macro precision:     {precision_macro:.4f}")
    print(f"Macro recall:        {recall_macro:.4f}")
    print(f"Macro F1-score:      {f1_macro:.4f}")
    print(f"Weighted precision:  {precision_weighted:.4f}")
    print(f"Weighted recall:     {recall_weighted:.4f}")
    print(f"Weighted F1-score:   {f1_weighted:.4f}")

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    report_text = classification_report(
        y_test,
        y_pred,
        labels=np.arange(EXPECTED_NUM_CLASSES),
        target_names=label_classes,
        zero_division=0
    )

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=np.arange(EXPECTED_NUM_CLASSES),
        target_names=label_classes,
        output_dict=True,
        zero_division=0
    )

    print("\nClassification Report")
    print("=" * 70)
    print(report_text)

    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(CLASSIFICATION_REPORT_CSV_PATH, index=True)

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=np.arange(EXPECTED_NUM_CLASSES)
    )

    cm_df = pd.DataFrame(
        cm,
        index=[f"True_{label}" for label in label_classes],
        columns=[f"Predicted_{label}" for label in label_classes]
    )

    cm_df.to_csv(CONFUSION_MATRIX_CSV_PATH, index=True)

    save_confusion_matrix_plot(
        cm=cm,
        class_names=label_classes,
        output_path=CONFUSION_MATRIX_IMAGE_PATH
    )

    # --------------------------------------------------------
    # Save test predictions
    # --------------------------------------------------------

    prediction_rows = []

    for i in range(len(y_test)):
        true_index = int(y_test[i])
        predicted_index = int(y_pred[i])

        row = {
            "sample_index": i,
            "true_label_index": true_index,
            "true_emotion": label_classes[true_index],
            "predicted_label_index": predicted_index,
            "predicted_emotion": label_classes[predicted_index],
            "correct_prediction": true_index == predicted_index,
            "predicted_confidence": float(np.max(y_pred_probabilities[i])),
        }

        # Save probability for each emotion
        for class_index, class_name in enumerate(label_classes):
            row[f"probability_{class_name}"] = float(
                y_pred_probabilities[i][class_index]
            )

        prediction_rows.append(row)

    predictions_df = pd.DataFrame(prediction_rows)
    predictions_df.to_csv(TEST_PREDICTIONS_CSV_PATH, index=False)

    # --------------------------------------------------------
    # Save evaluation summary text file
    # --------------------------------------------------------

    with open(EVALUATION_RESULTS_PATH, "w", encoding="utf-8") as file:
        file.write("Step 6: Formal Model Evaluation\n")
        file.write("=" * 70)
        file.write("\n\n")

        file.write("Project:\n")
        file.write("Real-Time Speech Emotion Recognition Using MFCC Feature Extraction and Deep Learning\n\n")

        file.write("Final Feature Setup:\n")
        file.write("- Sample rate: 16000 Hz\n")
        file.write("- Duration: 3.0 seconds\n")
        file.write("- Number of MFCC coefficients: 40\n")
        file.write("- Expected time steps: 94\n")
        file.write("- Feature shape per sample: (40, 94, 3)\n")
        file.write("- Channel 1: MFCC\n")
        file.write("- Channel 2: Delta MFCC\n")
        file.write("- Channel 3: Delta-Delta MFCC\n\n")

        file.write("Model and Data Files:\n")
        file.write(f"- Model path: {MODEL_PATH}\n")
        file.write(f"- X_test path: {X_TEST_PATH}\n")
        file.write(f"- y_test path: {Y_TEST_PATH}\n")
        file.write(f"- label_classes path: {LABEL_CLASSES_PATH}\n\n")

        file.write("Shapes:\n")
        file.write(f"- X_test shape: {X_test.shape}\n")
        file.write(f"- y_test shape: {y_test.shape}\n")
        file.write(f"- Model input shape: {model.input_shape}\n")
        file.write(f"- Model output shape: {model.output_shape}\n\n")

        file.write("Evaluation Metrics:\n")
        file.write(f"- Test loss: {test_loss:.4f}\n")
        file.write(f"- Test accuracy from model.evaluate: {test_accuracy_from_model:.4f}\n")
        file.write(f"- Accuracy score: {accuracy:.4f}\n")
        file.write(f"- Macro precision: {precision_macro:.4f}\n")
        file.write(f"- Macro recall: {recall_macro:.4f}\n")
        file.write(f"- Macro F1-score: {f1_macro:.4f}\n")
        file.write(f"- Weighted precision: {precision_weighted:.4f}\n")
        file.write(f"- Weighted recall: {recall_weighted:.4f}\n")
        file.write(f"- Weighted F1-score: {f1_weighted:.4f}\n\n")

        file.write("Classification Report:\n")
        file.write("-" * 70)
        file.write("\n")
        file.write(report_text)
        file.write("\n")

    # --------------------------------------------------------
    # Final verification
    # --------------------------------------------------------

    print("\nFiles saved successfully.")
    print("=" * 70)
    print(f"Evaluation results saved:      {EVALUATION_RESULTS_PATH}")
    print(f"Classification report saved:   {CLASSIFICATION_REPORT_CSV_PATH}")
    print(f"Confusion matrix image saved:  {CONFUSION_MATRIX_IMAGE_PATH}")
    print(f"Confusion matrix CSV saved:    {CONFUSION_MATRIX_CSV_PATH}")
    print(f"Test predictions CSV saved:    {TEST_PREDICTIONS_CSV_PATH}")

    print("\nVerification")
    print("=" * 70)
    print(f"evaluation_results.txt exists:    {EVALUATION_RESULTS_PATH.exists()}")
    print(f"classification_report.csv exists: {CLASSIFICATION_REPORT_CSV_PATH.exists()}")
    print(f"confusion_matrix.png exists:      {CONFUSION_MATRIX_IMAGE_PATH.exists()}")
    print(f"confusion_matrix.csv exists:      {CONFUSION_MATRIX_CSV_PATH.exists()}")
    print(f"test_predictions.csv exists:      {TEST_PREDICTIONS_CSV_PATH.exists()}")

    print("\nFinal Summary")
    print("=" * 70)
    print(f"Final test accuracy:  {accuracy:.4f}")
    print(f"Final macro F1-score: {f1_macro:.4f}")

    print("\nStep 6 completed successfully.")


# ============================================================
# Run script
# ============================================================

if __name__ == "__main__":
    main()