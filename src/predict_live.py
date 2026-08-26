import os
import sys
import numpy as np
import librosa
import tensorflow as tf

from record_audio import record_audio

# CONFIG
SAMPLE_RATE = 16000
DURATION = 3
TARGET_LENGTH = SAMPLE_RATE * DURATION  # 48000
N_MFCC = 40

MODEL_PATH = "models/emotion_model.h5"
MEAN_PATH = "models/mfcc_mean.npy"
STD_PATH = "models/mfcc_std.npy"
LABEL_PATH = "dataset/label_classes.npy"


def check_files():
    for path in [MODEL_PATH, MEAN_PATH, STD_PATH, LABEL_PATH]:
        if not os.path.exists(path):
            print(f"\nERROR: Missing file -> {path}")
            sys.exit(1)


def load_audio(file_path):
    try:
        audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)

        if len(audio) > TARGET_LENGTH:
            audio = audio[:TARGET_LENGTH]
        else:
            pad = TARGET_LENGTH - len(audio)
            audio = np.pad(audio, (0, pad))

        if len(audio) != TARGET_LENGTH:
            print("\nERROR: Audio length mismatch.")
            sys.exit(1)

        return audio

    except Exception as e:
        print("\nERROR loading audio:", e)
        sys.exit(1)


def extract_features(audio):
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    features = np.stack([mfcc, delta, delta2], axis=-1)

    if features.shape != (40, 94, 3):
        print("\nERROR: Feature shape mismatch.")
        print("Expected: (40, 94, 3)")
        print("Got:", features.shape)
        sys.exit(1)

    return features


def normalize(features, mean, std):
    return (features - mean) / std


def main():
    check_files()

    print("\n--- Live Emotion Prediction ---\n")

    # Load resources
    model = tf.keras.models.load_model(MODEL_PATH)
    mean = np.load(MEAN_PATH)
    std = np.load(STD_PATH)
    labels = np.load(LABEL_PATH)

    # Record audio
    file_path = record_audio()

    # Load + preprocess
    audio = load_audio(file_path)
    features = extract_features(audio)
    features = normalize(features, mean, std)

    # Add batch dimension
    X = np.expand_dims(features, axis=0)

    if X.shape != (1, 40, 94, 3):
        print("\nERROR: Model input shape incorrect:", X.shape)
        sys.exit(1)

    print("\nPrediction input shape:", X.shape)

    # Predict
    preds = model.predict(X)[0]

    # Top prediction
    top_idx = np.argmax(preds)
    emotion = labels[top_idx]
    confidence = preds[top_idx] * 100

    print(f"\nPredicted Emotion: {emotion}")
    print(f"Confidence: {confidence:.2f}%")

    # Top 3
    top3_idx = np.argsort(preds)[-3:][::-1]

    print("\nTop 3 predictions:")
    for i, idx in enumerate(top3_idx):
        print(f"{i+1}. {labels[idx]}: {preds[idx]*100:.2f}%")


if __name__ == "__main__":
    main()