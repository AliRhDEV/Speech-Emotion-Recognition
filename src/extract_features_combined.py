from pathlib import Path
import sys

import numpy as np
import pandas as pd
import librosa


# ============================================================
# Phase 10: Combined Dataset Feature Extraction
# MFCC + Delta + Delta-Delta
# Same final MFCC pipeline as the original project
# ============================================================

SAMPLE_RATE = 16000
DURATION = 3.0
TARGET_AUDIO_LENGTH = int(SAMPLE_RATE * DURATION)

N_MFCC = 40
N_FFT = 2048
HOP_LENGTH = 512
EXPECTED_TIME_STEPS = 94
EXPECTED_FEATURE_SHAPE = (40, 94, 3)

LABEL_CLASSES = np.array(
    [
        "Neutral",
        "Calm",
        "Happy",
        "Sad",
        "Angry",
        "Fearful",
        "Disgust",
        "Surprised",
    ]
)


def find_project_root():
    current = Path.cwd().resolve()

    for path in [current] + list(current.parents):
        if (path / "dataset_combined" / "combined_metadata.csv").exists():
            return path

    raise FileNotFoundError(
        "Could not find dataset_combined/combined_metadata.csv. "
        "Run src/build_combined_metadata.py first."
    )


def fix_audio_length(audio):
    """
    Makes every audio sample exactly 3 seconds:
    16000 Hz * 3 seconds = 48000 samples.
    """
    if len(audio) > TARGET_AUDIO_LENGTH:
        audio = audio[:TARGET_AUDIO_LENGTH]
    elif len(audio) < TARGET_AUDIO_LENGTH:
        pad_width = TARGET_AUDIO_LENGTH - len(audio)
        audio = np.pad(audio, (0, pad_width), mode="constant")

    return audio


def fix_time_steps(feature_2d):
    """
    Ensures every MFCC-like feature has exactly 94 time steps.
    Input shape:  (40, time_steps)
    Output shape: (40, 94)
    """
    current_steps = feature_2d.shape[1]

    if current_steps > EXPECTED_TIME_STEPS:
        feature_2d = feature_2d[:, :EXPECTED_TIME_STEPS]
    elif current_steps < EXPECTED_TIME_STEPS:
        pad_width = EXPECTED_TIME_STEPS - current_steps
        feature_2d = np.pad(
            feature_2d,
            pad_width=((0, 0), (0, pad_width)),
            mode="constant"
        )

    return feature_2d


def extract_feature(file_path):
    """
    Extracts:
    - MFCC
    - Delta MFCC
    - Delta-Delta MFCC

    Final shape:
    (40, 94, 3)
    """
    audio, _ = librosa.load(
        str(file_path),
        sr=SAMPLE_RATE,
        mono=True
    )

    audio = fix_audio_length(audio)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    mfcc = fix_time_steps(mfcc)

    delta = librosa.feature.delta(mfcc)
    delta_delta = librosa.feature.delta(mfcc, order=2)

    feature = np.stack([mfcc, delta, delta_delta], axis=-1)

    if feature.shape != EXPECTED_FEATURE_SHAPE:
        raise ValueError(
            f"Feature shape mismatch for {file_path}. "
            f"Expected {EXPECTED_FEATURE_SHAPE}, got {feature.shape}"
        )

    return feature.astype("float32")


def main():
    print("=" * 70)
    print("Phase 10: Extract Combined MFCC + Delta + Delta-Delta Features")
    print("=" * 70)

    print("\nSettings:")
    print(f"Sample rate: {SAMPLE_RATE} Hz")
    print(f"Duration: {DURATION} seconds")
    print(f"Target audio length: {TARGET_AUDIO_LENGTH} samples")
    print(f"Number of MFCC coefficients: {N_MFCC}")
    print(f"Expected time steps: {EXPECTED_TIME_STEPS}")
    print(f"Expected feature shape per sample: {EXPECTED_FEATURE_SHAPE}")

    project_root = find_project_root()

    combined_dir = project_root / "dataset_combined"
    models_combined_dir = project_root / "models_combined"
    models_combined_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = combined_dir / "combined_metadata.csv"

    X_output_path = combined_dir / "X.npy"
    y_output_path = combined_dir / "y.npy"
    label_classes_output_path = combined_dir / "label_classes.npy"

    mean_output_path = models_combined_dir / "mfcc_mean.npy"
    std_output_path = models_combined_dir / "mfcc_std.npy"

    metadata = pd.read_csv(metadata_path)

    required_columns = {"file_path", "emotion", "label", "source_dataset"}

    if not required_columns.issubset(metadata.columns):
        raise ValueError(
            f"combined_metadata.csv must contain these columns: {required_columns}"
        )

    print(f"\nMetadata loaded successfully: {metadata_path}")
    print(f"Number of rows: {len(metadata)}")

    print("\nDataset counts:")
    print(metadata["source_dataset"].value_counts())

    print("\nEmotion counts:")
    print(metadata["emotion"].value_counts().reindex(LABEL_CLASSES, fill_value=0))

    features = []
    labels = []

    failed_files = []

    print("\nProcessing audio files...")

    for index, row in metadata.iterrows():
        file_path = Path(row["file_path"])
        label = int(row["label"])

        try:
            feature = extract_feature(file_path)
            features.append(feature)
            labels.append(label)
        except Exception as error:
            failed_files.append((str(file_path), str(error)))

        if (index + 1) % 250 == 0:
            print(f"Processed {index + 1}/{len(metadata)} files...")

    if not features:
        raise RuntimeError("No features were extracted. Check your audio file paths.")

    X = np.array(features, dtype="float32")
    y = np.array(labels, dtype="int64")

    print("\nRaw extracted feature shape:")
    print(f"X shape before normalization: {X.shape}")
    print(f"y shape: {y.shape}")

    if X.ndim != 4:
        raise ValueError(f"X should be 4D, but got shape {X.shape}")

    if X.shape[1:] != EXPECTED_FEATURE_SHAPE:
        raise ValueError(
            f"Expected feature shape {EXPECTED_FEATURE_SHAPE}, but got {X.shape[1:]}"
        )

    # Same idea as the original project:
    # normalize features and save the mean/std separately.
    mfcc_mean = np.mean(X).astype("float32")
    mfcc_std = (np.std(X) + 1e-8).astype("float32")

    X = (X - mfcc_mean) / mfcc_std

    np.save(X_output_path, X)
    np.save(y_output_path, y)
    np.save(label_classes_output_path, LABEL_CLASSES)

    np.save(mean_output_path, np.array(mfcc_mean, dtype="float32"))
    np.save(std_output_path, np.array(mfcc_std, dtype="float32"))

    print("\n" + "=" * 70)
    print("Combined Feature Extraction Completed")
    print("=" * 70)

    print(f"Succeeded files: {len(features)}")
    print(f"Failed files: {len(failed_files)}")

    if failed_files:
        failed_output_path = combined_dir / "failed_files.txt"
        with open(failed_output_path, "w", encoding="utf-8") as file:
            for path, error in failed_files:
                file.write(f"{path}\n{error}\n\n")

        print(f"Failed file list saved to: {failed_output_path}")

    print("\nSaved files:")
    print(f"X: {X_output_path}")
    print(f"y: {y_output_path}")
    print(f"label_classes: {label_classes_output_path}")
    print(f"mfcc_mean: {mean_output_path}")
    print(f"mfcc_std: {std_output_path}")

    print("\nFinal shapes:")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"label_classes shape: {LABEL_CLASSES.shape}")

    print("\nCorrect model input shape later:")
    print("(None, 40, 94, 3)")

    print("\nImportant:")
    print("This did NOT overwrite dataset/X.npy or models/emotion_model.h5.")
    print("Do not update Streamlit yet.")
    print("Next phase will train a model using dataset_combined/X.npy.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\n" + "=" * 70)
        print("ERROR")
        print("=" * 70)
        print(error)
        sys.exit(1)