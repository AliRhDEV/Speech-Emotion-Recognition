"""
Step 4: Audio Preprocessing and MFCC Feature Extraction

This script:
1. Reads dataset/metadata.csv
2. Loads each WAV audio file
3. Resamples audio to 16000 Hz
4. Trims optional silence
5. Pads or trims audio to exactly 3 seconds
6. Normalizes amplitude
7. Extracts MFCC features
8. Saves:
   - dataset/X_mfcc.npy
   - dataset/y_labels.npy
   - dataset/label_classes.npy

Run from the project root:

python src/preprocess.py
"""

from pathlib import Path
import math
import numpy as np
import pandas as pd
import librosa


# ============================================================
# Fixed project settings
# ============================================================

SAMPLE_RATE = 16000
DURATION = 3.0
TARGET_AUDIO_LENGTH = int(SAMPLE_RATE * DURATION)

N_MFCC = 40
N_FFT = 1024
HOP_LENGTH = 512

# For 3 seconds at 16000 Hz with hop_length 512:
# Expected time frames = ceil(48000 / 512) = 94
EXPECTED_TIME_STEPS = math.ceil(TARGET_AUDIO_LENGTH / HOP_LENGTH)

TARGET_EMOTIONS = [
    "Neutral",
    "Calm",
    "Happy",
    "Sad",
    "Angry",
    "Fearful",
    "Disgust",
    "Surprised",
]

LABEL_TO_INDEX = {emotion: index for index, emotion in enumerate(TARGET_EMOTIONS)}

# RAVDESS emotion codes from filenames
RAVDESS_CODE_TO_EMOTION = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fearful",
    "07": "Disgust",
    "08": "Surprised",
}

EMOTION_ALIASES = {
    "neutral": "Neutral",
    "calm": "Calm",
    "happy": "Happy",
    "sad": "Sad",
    "angry": "Angry",
    "fearful": "Fearful",
    "fear": "Fearful",
    "disgust": "Disgust",
    "disgusted": "Disgust",
    "surprised": "Surprised",
    "surprise": "Surprised",
}


# ============================================================
# Path settings
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "dataset"
METADATA_PATH = DATASET_DIR / "metadata.csv"

X_OUTPUT_PATH = DATASET_DIR / "X_mfcc.npy"
Y_OUTPUT_PATH = DATASET_DIR / "y_labels.npy"
CLASSES_OUTPUT_PATH = DATASET_DIR / "label_classes.npy"


# ============================================================
# Metadata loading
# ============================================================

def load_metadata(metadata_path: Path) -> pd.DataFrame:
    """
    Load metadata.csv.

    Expected metadata should contain:
    - a column for audio path, such as: file_path, filepath, path, audio_path, filename
    - a column for emotion label, such as: emotion, label, emotion_label
    """

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"metadata.csv was not found at: {metadata_path}\n"
            "Please make sure Step 2 created dataset/metadata.csv."
        )

    df = pd.read_csv(metadata_path)

    if df.empty:
        raise ValueError("metadata.csv exists, but it is empty.")

    return df


def find_column(df: pd.DataFrame, possible_names: list[str]) -> str | None:
    """
    Find a column in the dataframe using a list of possible names.
    """

    lower_columns = {col.lower(): col for col in df.columns}

    for name in possible_names:
        if name.lower() in lower_columns:
            return lower_columns[name.lower()]

    return None


def get_path_column(df: pd.DataFrame) -> str:
    """
    Detect the audio file path column from metadata.csv.
    """

    possible_path_columns = [
        "file_path",
        "filepath",
        "path",
        "audio_path",
        "wav_path",
        "filename",
        "file_name",
    ]

    path_col = find_column(df, possible_path_columns)

    if path_col is None:
        raise ValueError(
            "Could not find an audio path column in metadata.csv.\n"
            "Expected one of these columns:\n"
            f"{possible_path_columns}\n"
            f"Found columns: {list(df.columns)}"
        )

    return path_col


def get_label_column(df: pd.DataFrame) -> str:
    """
    Detect the emotion label column from metadata.csv.
    """

    possible_label_columns = [
        "emotion",
        "label",
        "emotion_label",
        "emotion_name",
        "class",
    ]

    label_col = find_column(df, possible_label_columns)

    if label_col is None:
        raise ValueError(
            "Could not find an emotion label column in metadata.csv.\n"
            "Expected one of these columns:\n"
            f"{possible_label_columns}\n"
            f"Found columns: {list(df.columns)}"
        )

    return label_col


# ============================================================
# Audio path and label handling
# ============================================================

def resolve_audio_path(raw_path: str) -> Path:
    """
    Convert the path stored in metadata.csv into a valid Path object.

    This function tries multiple possibilities because metadata.csv may store:
    - full path
    - path relative to project root
    - path relative to dataset folder
    - only filename
    """

    raw_path = str(raw_path).strip()
    path = Path(raw_path)

    candidates = []

    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.append(PROJECT_ROOT / path)
        candidates.append(DATASET_DIR / path)
        candidates.append(path)

        # Extra fallback if metadata only stores the filename
        candidates.append(DATASET_DIR / "RAVDESS" / path.name)

    for candidate in candidates:
        if candidate.exists():
            return candidate

    # Return the most likely path for error reporting
    return candidates[0]


def normalize_emotion_label(label) -> str | None:
    """
    Convert different possible label formats into the standard emotion names.

    Examples:
    - "happy" -> "Happy"
    - "Fear" -> "Fearful"
    - "03" -> "Happy"
    - 3 -> "Happy"
    """

    if pd.isna(label):
        return None

    label_str = str(label).strip()

    # Handle numeric RAVDESS codes
    if label_str.isdigit():
        code = label_str.zfill(2)
        return RAVDESS_CODE_TO_EMOTION.get(code)

    # Handle float values like 3.0
    try:
        float_value = float(label_str)
        int_value = int(float_value)

        if float_value == int_value:
            code = str(int_value).zfill(2)
            if code in RAVDESS_CODE_TO_EMOTION:
                return RAVDESS_CODE_TO_EMOTION[code]
    except ValueError:
        pass

    # Handle emotion names
    lower_label = label_str.lower()
    return EMOTION_ALIASES.get(lower_label)


def encode_emotion(emotion_name: str) -> int:
    """
    Convert emotion name to numeric label.
    """

    if emotion_name not in LABEL_TO_INDEX:
        raise ValueError(f"Unknown emotion label: {emotion_name}")

    return LABEL_TO_INDEX[emotion_name]


# ============================================================
# Audio preprocessing
# ============================================================

def load_audio_file(audio_path: Path) -> tuple[np.ndarray, int]:
    """
    Load an audio file using librosa.

    The audio is first loaded using its original sample rate.
    Then it is resampled manually to SAMPLE_RATE if needed.
    """

    y, original_sr = librosa.load(audio_path, sr=None, mono=True)

    if original_sr != SAMPLE_RATE:
        y = librosa.resample(y=y, orig_sr=original_sr, target_sr=SAMPLE_RATE)

    return y, SAMPLE_RATE


def trim_silence(y: np.ndarray, top_db: int = 25) -> np.ndarray:
    """
    Remove leading and trailing silence.

    top_db controls the silence threshold in decibels.
    Smaller values usually trim more aggressively.
    Larger values may keep more quiet audio.
    """

    trimmed_audio, _ = librosa.effects.trim(y, top_db=top_db)
    return trimmed_audio


def normalize_amplitude(y: np.ndarray) -> np.ndarray:
    """
    Normalize audio amplitude to the range [-1, 1].

    This helps reduce volume differences between recordings.
    """

    max_amplitude = np.max(np.abs(y))

    if max_amplitude == 0:
        return y

    return y / max_amplitude


def fix_audio_length(y: np.ndarray) -> np.ndarray:
    """
    Pad or trim audio to exactly 3 seconds.

    At 16000 Hz:
    3 seconds = 48000 samples
    """

    if len(y) > TARGET_AUDIO_LENGTH:
        y = y[:TARGET_AUDIO_LENGTH]

    elif len(y) < TARGET_AUDIO_LENGTH:
        padding_amount = TARGET_AUDIO_LENGTH - len(y)
        y = np.pad(y, (0, padding_amount), mode="constant")

    return y


def preprocess_audio(
    audio_path: Path,
    use_silence_trim: bool = True,
    use_amplitude_normalization: bool = True,
) -> np.ndarray:
    """
    Full preprocessing pipeline for one audio file.

    Steps:
    1. Load audio
    2. Resample to 16000 Hz
    3. Optionally trim silence
    4. Optionally normalize amplitude
    5. Pad or trim to exactly 3 seconds
    """

    y, _ = load_audio_file(audio_path)

    if use_silence_trim:
        y = trim_silence(y)

    if use_amplitude_normalization:
        y = normalize_amplitude(y)

    y = fix_audio_length(y)

    return y


# ============================================================
# MFCC extraction
# ============================================================

def fix_mfcc_shape(mfcc: np.ndarray) -> np.ndarray:
    """
    Make sure every MFCC array has the same shape:
    (N_MFCC, EXPECTED_TIME_STEPS)

    Example:
    (40, 94)
    """

    current_time_steps = mfcc.shape[1]

    if current_time_steps > EXPECTED_TIME_STEPS:
        mfcc = mfcc[:, :EXPECTED_TIME_STEPS]

    elif current_time_steps < EXPECTED_TIME_STEPS:
        padding_amount = EXPECTED_TIME_STEPS - current_time_steps
        mfcc = np.pad(
            mfcc,
            pad_width=((0, 0), (0, padding_amount)),
            mode="constant",
        )

    return mfcc


def extract_mfcc(y: np.ndarray) -> np.ndarray:
    """
    Extract MFCC features from a preprocessed audio signal.

    Output shape:
    (N_MFCC, EXPECTED_TIME_STEPS)
    """

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )

    mfcc = fix_mfcc_shape(mfcc)

    return mfcc.astype(np.float32)


# ============================================================
# Full dataset processing
# ============================================================

def process_dataset() -> None:
    """
    Process the full dataset using metadata.csv.
    """

    print("=" * 60)
    print("Step 4: Audio Preprocessing and MFCC Feature Extraction")
    print("=" * 60)

    try:
        metadata = load_metadata(METADATA_PATH)
    except Exception as error:
        print(f"\nError loading metadata.csv:\n{error}")
        return

    try:
        path_col = get_path_column(metadata)
        label_col = get_label_column(metadata)
    except Exception as error:
        print(f"\nError reading metadata columns:\n{error}")
        return

    print(f"\nMetadata loaded successfully.")
    print(f"Number of rows in metadata.csv: {len(metadata)}")
    print(f"Audio path column: {path_col}")
    print(f"Emotion label column: {label_col}")

    X_features = []
    y_labels = []

    failed_files = []
    missing_files = []

    success_count = 0
    fail_count = 0

    print("\nProcessing audio files...\n")

    for index, row in metadata.iterrows():
        raw_audio_path = row[path_col]
        raw_label = row[label_col]

        audio_path = resolve_audio_path(raw_audio_path)
        emotion_name = normalize_emotion_label(raw_label)

        if emotion_name is None:
            fail_count += 1
            failed_files.append(
                {
                    "index": index,
                    "file": str(raw_audio_path),
                    "reason": f"Invalid emotion label: {raw_label}",
                }
            )
            continue

        if not audio_path.exists():
            fail_count += 1
            missing_files.append(str(audio_path))
            failed_files.append(
                {
                    "index": index,
                    "file": str(audio_path),
                    "reason": "Audio file missing",
                }
            )
            continue

        try:
            y_audio = preprocess_audio(
                audio_path,
                use_silence_trim=True,
                use_amplitude_normalization=True,
            )

            mfcc = extract_mfcc(y_audio)

            if mfcc.shape != (N_MFCC, EXPECTED_TIME_STEPS):
                raise ValueError(
                    f"Incorrect MFCC shape: {mfcc.shape}, "
                    f"expected {(N_MFCC, EXPECTED_TIME_STEPS)}"
                )

            label_index = encode_emotion(emotion_name)

            X_features.append(mfcc)
            y_labels.append(label_index)

            success_count += 1

        except Exception as error:
            fail_count += 1
            failed_files.append(
                {
                    "index": index,
                    "file": str(audio_path),
                    "reason": str(error),
                }
            )

    if len(X_features) == 0:
        print("\nNo audio files were processed successfully.")
        print("Please check your metadata.csv and audio file paths.")
        return

    X_features = np.array(X_features, dtype=np.float32)
    y_labels = np.array(y_labels, dtype=np.int64)
    label_classes = np.array(TARGET_EMOTIONS)

    np.save(X_OUTPUT_PATH, X_features)
    np.save(Y_OUTPUT_PATH, y_labels)
    np.save(CLASSES_OUTPUT_PATH, label_classes)

    print("\n" + "=" * 60)
    print("Preprocessing completed.")
    print("=" * 60)

    print(f"\nSucceeded files: {success_count}")
    print(f"Failed files: {fail_count}")

    print(f"\nX feature shape: {X_features.shape}")
    print(f"y label shape: {y_labels.shape}")

    print("\nCNN input shape later will be:")
    print(f"{X_features.shape}  -> before channel dimension")
    print(f"{X_features.shape + (1,)} -> after adding channel dimension")

    print("\nLabel mapping:")
    for emotion, index in LABEL_TO_INDEX.items():
        print(f"{index}: {emotion}")

    print("\nSaved files:")
    print(f"X features: {X_OUTPUT_PATH}")
    print(f"y labels: {Y_OUTPUT_PATH}")
    print(f"label classes: {CLASSES_OUTPUT_PATH}")

    if missing_files:
        print("\nMissing files:")
        for missing_file in missing_files[:10]:
            print(f"- {missing_file}")

        if len(missing_files) > 10:
            print(f"... and {len(missing_files) - 10} more missing files.")

    if failed_files:
        print("\nFailed file report:")
        for failed in failed_files[:10]:
            print(
                f"- Row {failed['index']} | File: {failed['file']} | "
                f"Reason: {failed['reason']}"
            )

        if len(failed_files) > 10:
            print(f"... and {len(failed_files) - 10} more failed files.")


# ============================================================
# Verification
# ============================================================

def verify_processed_files() -> None:
    """
    Verify that preprocessing output files exist and are correct.
    """

    print("\n" + "=" * 60)
    print("Verification")
    print("=" * 60)

    required_files = [
        X_OUTPUT_PATH,
        Y_OUTPUT_PATH,
        CLASSES_OUTPUT_PATH,
    ]

    for file_path in required_files:
        if not file_path.exists():
            print(f"Missing file: {file_path}")
            return

    X = np.load(X_OUTPUT_PATH)
    y = np.load(Y_OUTPUT_PATH)
    classes = np.load(CLASSES_OUTPUT_PATH, allow_pickle=True)

    print("\nLoaded saved NumPy files successfully.")

    print(f"X_mfcc shape: {X.shape}")
    print(f"y_labels shape: {y.shape}")
    print(f"label_classes shape: {classes.shape}")

    if X.ndim != 3:
        print("Error: X should have 3 dimensions: (samples, n_mfcc, time_steps)")
        return

    if X.shape[1] != N_MFCC:
        print(f"Error: Expected {N_MFCC} MFCC coefficients, got {X.shape[1]}")
        return

    if X.shape[2] != EXPECTED_TIME_STEPS:
        print(
            f"Error: Expected {EXPECTED_TIME_STEPS} time steps, "
            f"got {X.shape[2]}"
        )
        return

    if len(X) != len(y):
        print("Error: Number of feature samples does not match number of labels.")
        return

    if np.isnan(X).any():
        print("Error: NaN values found in X_mfcc.npy")
        return
    if not np.isfinite(X).all():
        print("Error: Infinite or invalid values found in X_mfcc.npy")
        return

    unique_labels = np.unique(y)

    if len(unique_labels) != 8:
        print(f"Warning: Expected 8 classes, but found {len(unique_labels)} classes.")
        print(f"Found labels: {unique_labels}")
    else:
        print("Labels contain 8 classes.")

    print("\nLabel classes:")
    for index, class_name in enumerate(classes):
        print(f"{index}: {class_name}")

    print("\nVerification completed successfully.")
    print("The dataset is ready for Step 5: CNN model training.")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    process_dataset()
    verify_processed_files()