import os
import sys
import numpy as np
import librosa
import tensorflow as tf
import matplotlib.pyplot as plt

# ==============================
# CONFIGURATION
# ==============================
SAMPLE_RATE = 16000
DURATION = 3.0
TARGET_LENGTH = int(SAMPLE_RATE * DURATION)  # 48000
N_MFCC = 40
EXPECTED_SHAPE = (40, 94, 3)

MODEL_PATH = "models/emotion_model.h5"
MEAN_PATH = "models/mfcc_mean.npy"
STD_PATH = "models/mfcc_std.npy"
LABELS_PATH = "dataset/label_classes.npy"


# ==============================
# OPTIONAL VISUALIZATION
# ==============================
def plot_waveform(signal, sr):
    plt.figure(figsize=(10, 3))
    plt.title("Waveform")
    plt.plot(signal)
    plt.show()


def plot_mfcc(mfcc):
    plt.figure(figsize=(10, 4))
    plt.title("MFCC")
    plt.imshow(mfcc, aspect='auto', origin='lower')
    plt.colorbar()
    plt.show()


# ==============================
# AUDIO PREPROCESSING
# ==============================
def preprocess_audio(file_path, mean, std):
    if not os.path.exists(file_path):
        print(f"\nERROR: Audio file not found: {file_path}")
        sys.exit(1)

    print("\nLoading audio...")
    signal, sr = librosa.load(file_path, sr=SAMPLE_RATE)

    print(f"Original length: {len(signal)} samples")

    # Pad or trim
    if len(signal) < TARGET_LENGTH:
        pad_width = TARGET_LENGTH - len(signal)
        signal = np.pad(signal, (0, pad_width))
    else:
        signal = signal[:TARGET_LENGTH]

    print(f"Processed length: {len(signal)} samples")

    # Extract MFCC
    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC
    )

    # Delta & Delta-Delta
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    # Stack channels
    features = np.stack([mfcc, delta, delta2], axis=-1)

    print(f"Feature shape before check: {features.shape}")

    if features.shape != EXPECTED_SHAPE:
        print("\nERROR: Feature shape mismatch!")
        print(f"Expected: {EXPECTED_SHAPE}, Got: {features.shape}")
        sys.exit(1)

    # Normalize
    features = (features - mean) / std

    return features


# ==============================
# MAIN PREDICTION FUNCTION
# ==============================
def predict(file_path):
    # Load model
    if not os.path.exists(MODEL_PATH):
        print(f"\nERROR: Model file not found: {MODEL_PATH}")
        sys.exit(1)

    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully.")

    # Check input shape
    expected_input = (None, 40, 94, 3)
    if model.input_shape != expected_input:
        print("\nERROR: Model input shape mismatch!")
        print(f"Expected: {expected_input}, Got: {model.input_shape}")
        sys.exit(1)

    # Load mean/std
    if not os.path.exists(MEAN_PATH) or not os.path.exists(STD_PATH):
        print("\nERROR: Mean/Std files not found.")
        sys.exit(1)

    mean = np.load(MEAN_PATH)
    std = np.load(STD_PATH)
    print("Mean and Std loaded successfully.")

    # Load labels
    if not os.path.exists(LABELS_PATH):
        print("\nERROR: label_classes.npy not found.")
        sys.exit(1)

    labels = np.load(LABELS_PATH)
    print("Label classes loaded successfully.")

    # Preprocess audio
    features = preprocess_audio(file_path, mean, std)

    # Add batch dimension
    features = np.expand_dims(features, axis=0)

    print(f"Final input shape: {features.shape}")

    if features.shape != (1, 40, 94, 3):
        print("\nERROR: Final input shape incorrect!")
        sys.exit(1)

    # Prediction
    predictions = model.predict(features)[0]

    # Top prediction
    predicted_index = np.argmax(predictions)
    predicted_label = labels[predicted_index]
    confidence = predictions[predicted_index] * 100

    print("\n==============================")
    print(f"Predicted Emotion: {predicted_label}")
    print(f"Confidence: {confidence:.2f}%")

    # Top 3
    top_indices = np.argsort(predictions)[::-1][:3]

    print("\nTop 3 predictions:")
    for i, idx in enumerate(top_indices):
        print(f"{i+1}. {labels[idx]}: {predictions[idx]*100:.2f}%")

    print("==============================\n")


# ==============================
# CLI ENTRY POINT
# ==============================
if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("\nUsage:")
        print("python src/predict_audio.py path/to/audio.wav")
        sys.exit(1)

    audio_path = sys.argv[1]
    predict(audio_path)