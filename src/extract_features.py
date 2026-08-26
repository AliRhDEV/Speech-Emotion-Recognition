"""
Phase 4 Improved Feature Extraction:
MFCC + Delta MFCC + Delta-Delta MFCC

Project:
Real-Time Speech Emotion Recognition Using MFCC Feature Extraction and Deep Learning

This script creates stronger CNN input features with 3 channels:

Channel 1: MFCC
Channel 2: Delta MFCC
Channel 3: Delta-Delta MFCC

Output shape example:
(number_of_samples, 40, 94, 3)

Saved files:
- dataset/X_mfcc_3channel.npy
- dataset/y_labels.npy
- dataset/label_classes.npy

Run from the project root:
python src/extract_features.py
"""

from pathlib import Path
from collections import Counter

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

# For 3 seconds at 16000 Hz and hop_length 512, this is normally 94.
# We still fix the shape manually to guarantee consistency.
EXPECTED_TIME_STEPS = 94

USE_SILENCE_TRIM = True
USE_AMPLITUDE_NORMALIZATION = True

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
INDEX_TO_LABEL = {index: emotion for emotion, index in LABEL_TO_INDEX.items()}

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
RAVDESS_DIR = DATASET_DIR / "RAVDESS"
METADATA_PATH = DATASET_DIR / "metadata.csv"

X_OUTPUT_PATH = DATASET_DIR / "X_mfcc_3channel.npy"
Y_OUTPUT_PATH = DATASET_DIR / "y_labels.npy"
CLASSES_OUTPUT_PATH = DATASET_DIR / "label_classes.npy"


# ============================================================
# Metadata helpers
# ============================================================

def find_column(df: pd.DataFrame, possible_names: list[str]) -> str | None:
    """
    Find a dataframe column using several possible names.
    This makes the script flexible if metadata column names change.
    """

    lower_columns = {column.lower(): column for column in df.columns}

    for name in possible_names:
        if name.lower() in lower_columns:
            return lower_columns[name.lower()]

    return None


def load_metadata_if_available() -> pd.DataFrame | None:
    """
    Load dataset/metadata.csv if it exists.

    If metadata.csv does not exist, the script will later scan the RAVDESS folder
    and extract labels from filenames.
    """

    if not METADATA_PATH.exists():
        print("metadata.csv was not found.")
        print("The script will try to scan dataset/RAVDESS and extract labels from filenames.")
        return None

    metadata = pd.read_csv(METADATA_PATH)

    if metadata.empty:
        print("metadata.csv exists, but it is empty.")
        print("The script will try to scan dataset/RAVDESS instead.")
        return None

    print("metadata.csv loaded successfully.")
    print(f"Number of rows in metadata.csv: {len(metadata)}")

    return metadata


def get_path_column(df: pd.DataFrame) -> str | None:
    """
    Detect the audio path column in metadata.csv.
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

    return find_column(df, possible_path_columns)


def get_label_column(df: pd.DataFrame) -> str | None:
    """
    Detect the emotion label column in metadata.csv.
    """

    possible_label_columns = [
        "emotion",
        "label",
        "emotion_label",
        "emotion_name",
        "class",
    ]

    return find_column(df, possible_label_columns)


def resolve_audio_path(raw_path: str) -> Path:
    """
    Convert a path from metadata.csv into a real file path.

    The metadata may contain:
    - full absolute path
    - path relative to the project root
    - path relative to dataset/
    - only the filename
    """

    raw_path = str(raw_path).strip()
    path = Path(raw_path)

    candidates = []

    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.append(PROJECT_ROOT / path)
        candidates.append(DATASET_DIR / path)
        candidates.append(RAVDESS_DIR / path.name)
        candidates.append(path)

    for candidate in candidates:
        if candidate.exists():
            return candidate

    # Return the most likely path for error reporting.
    return candidates[0]


def normalize_emotion_label(label) -> str | None:
    """
    Convert labels into the standard target emotion names.

    Examples:
    - "happy" -> "Happy"
    - "Fear" -> "Fearful"
    - "03" -> "Happy"
    - 3 -> "Happy"
    """

    if pd.isna(label):
        return None

    label_string = str(label).strip()

    # Handle numeric RAVDESS codes, such as 1, 01, 3, 03.
    if label_string.isdigit():
        code = label_string.zfill(2)
        return RAVDESS_CODE_TO_EMOTION.get(code)

    # Handle float-like labels, such as 3.0.
    try:
        float_value = float(label_string)
        int_value = int(float_value)

        if float_value == int_value:
            code = str(int_value).zfill(2)
            return RAVDESS_CODE_TO_EMOTION.get(code)
    except ValueError:
        pass

    # Handle emotion names.
    return EMOTION_ALIASES.get(label_string.lower())


def extract_emotion_from_ravdess_filename(audio_path: Path) -> str | None:
    """
    Extract emotion from a RAVDESS filename.

    Example filename:
    03-01-05-01-02-01-12.wav

    The third part is the emotion code:
    05 = Angry
    """

    parts = audio_path.stem.split("-")

    if len(parts) < 3:
        return None

    emotion_code = parts[2]
    return RAVDESS_CODE_TO_EMOTION.get(emotion_code)


def build_file_list_from_metadata(metadata: pd.DataFrame) -> list[tuple[Path, str]]:
    """
    Build a list of (audio_path, emotion_name) from metadata.csv.
    """

    path_column = get_path_column(metadata)
    label_column = get_label_column(metadata)

    if path_column is None:
        raise ValueError(
            "Could not find an audio path column in metadata.csv. "
            "Expected a column like file_path, file_name, filename, or audio_path."
        )

    print(f"Audio path column: {path_column}")

    if label_column is None:
        print("No emotion label column found.")
        print("The script will try to extract labels from RAVDESS filenames.")
    else:
        print(f"Emotion label column: {label_column}")

    file_list = []

    for _, row in metadata.iterrows():
        audio_path = resolve_audio_path(row[path_column])

        if label_column is not None:
            emotion_name = normalize_emotion_label(row[label_column])
        else:
            emotion_name = extract_emotion_from_ravdess_filename(audio_path)

        file_list.append((audio_path, emotion_name))

    return file_list


def build_file_list_from_folder() -> list[tuple[Path, str]]:
    """
    Build a list of (audio_path, emotion_name) by scanning dataset/RAVDESS.
    """

    if not RAVDESS_DIR.exists():
        raise FileNotFoundError(
            f"RAVDESS folder was not found at: {RAVDESS_DIR}\n"
            "Please make sure your WAV files are inside dataset/RAVDESS."
        )

    wav_files = sorted(RAVDESS_DIR.rglob("*.wav"))

    if len(wav_files) == 0:
        raise FileNotFoundError(
            f"No WAV files were found inside: {RAVDESS_DIR}"
        )

    file_list = []

    for audio_path in wav_files:
        emotion_name = extract_emotion_from_ravdess_filename(audio_path)
        file_list.append((audio_path, emotion_name))

    print(f"Found {len(file_list)} WAV files by scanning dataset/RAVDESS.")

    return file_list


# ============================================================
# Audio preprocessing
# ============================================================

def load_audio_file(audio_path: Path) -> np.ndarray:
    """
    Load audio using librosa.

    sr=SAMPLE_RATE makes librosa resample the audio to the selected sample rate.
    mono=True converts the signal to one channel.
    """

    audio, _ = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True,
    )

    return audio


def trim_silence(audio: np.ndarray, top_db: int = 25) -> np.ndarray:
    """
    Remove leading and trailing silence.

    top_db is the silence threshold in decibels.
    Smaller values usually trim more aggressively.
    """

    trimmed_audio, _ = librosa.effects.trim(audio, top_db=top_db)
    return trimmed_audio


def normalize_amplitude(audio: np.ndarray) -> np.ndarray:
    """
    Normalize audio amplitude to reduce volume differences.

    This scales the audio to approximately the range [-1, 1].
    """

    max_amplitude = np.max(np.abs(audio))

    if max_amplitude == 0:
        return audio

    return audio / max_amplitude


def fix_audio_length(audio: np.ndarray) -> np.ndarray:
    """
    Pad or trim audio to exactly DURATION seconds.

    For 16000 Hz and 3 seconds:
    target length = 48000 samples
    """

    if len(audio) > TARGET_AUDIO_LENGTH:
        audio = audio[:TARGET_AUDIO_LENGTH]

    elif len(audio) < TARGET_AUDIO_LENGTH:
        padding_amount = TARGET_AUDIO_LENGTH - len(audio)
        audio = np.pad(audio, (0, padding_amount), mode="constant")

    return audio


def preprocess_audio(audio_path: Path) -> np.ndarray:
    """
    Full preprocessing for one audio file.

    Steps:
    1. Load audio
    2. Resample to SAMPLE_RATE
    3. Optionally trim silence
    4. Optionally normalize amplitude
    5. Pad or trim to fixed duration
    """

    audio = load_audio_file(audio_path)

    if USE_SILENCE_TRIM:
        audio = trim_silence(audio)

    if USE_AMPLITUDE_NORMALIZATION:
        audio = normalize_amplitude(audio)

    audio = fix_audio_length(audio)

    return audio.astype(np.float32)


# ============================================================
# Feature extraction
# ============================================================

def fix_feature_time_steps(feature: np.ndarray) -> np.ndarray:
    """
    Make sure every feature matrix has the same time dimension.

    Expected shape:
    (N_MFCC, EXPECTED_TIME_STEPS)
    """

    current_time_steps = feature.shape[1]

    if current_time_steps > EXPECTED_TIME_STEPS:
        feature = feature[:, :EXPECTED_TIME_STEPS]

    elif current_time_steps < EXPECTED_TIME_STEPS:
        padding_amount = EXPECTED_TIME_STEPS - current_time_steps
        feature = np.pad(
            feature,
            pad_width=((0, 0), (0, padding_amount)),
            mode="constant",
        )

    return feature


def extract_mfcc_3channel(audio: np.ndarray) -> np.ndarray:
    """
    Extract MFCC, Delta MFCC, and Delta-Delta MFCC.

    Returns:
    feature_3channel with shape:
    (N_MFCC, EXPECTED_TIME_STEPS, 3)
    """

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )

    mfcc = fix_feature_time_steps(mfcc)

    delta_mfcc = librosa.feature.delta(mfcc, order=1)
    delta2_mfcc = librosa.feature.delta(mfcc, order=2)

    delta_mfcc = fix_feature_time_steps(delta_mfcc)
    delta2_mfcc = fix_feature_time_steps(delta2_mfcc)

    feature_3channel = np.stack(
        [mfcc, delta_mfcc, delta2_mfcc],
        axis=-1,
    )

    expected_shape = (N_MFCC, EXPECTED_TIME_STEPS, 3)

    if feature_3channel.shape != expected_shape:
        raise ValueError(
            f"Incorrect feature shape: {feature_3channel.shape}. "
            f"Expected: {expected_shape}"
        )

    return feature_3channel.astype(np.float32)


# ============================================================
# Dataset processing
# ============================================================

def process_dataset() -> None:
    """
    Process the full RAVDESS dataset and save improved 3-channel features.
    """

    print("=" * 70)
    print("Phase 4 Improved Feature Extraction")
    print("MFCC + Delta MFCC + Delta-Delta MFCC")
    print("=" * 70)

    print("\nSettings:")
    print(f"Sample rate: {SAMPLE_RATE} Hz")
    print(f"Duration: {DURATION} seconds")
    print(f"Target audio length: {TARGET_AUDIO_LENGTH} samples")
    print(f"Number of MFCC coefficients: {N_MFCC}")
    print(f"Expected time steps: {EXPECTED_TIME_STEPS}")
    print(f"Expected feature shape per sample: ({N_MFCC}, {EXPECTED_TIME_STEPS}, 3)")

    if not DATASET_DIR.exists():
        print(f"\nError: dataset folder was not found at: {DATASET_DIR}")
        return

    try:
        metadata = load_metadata_if_available()

        if metadata is not None:
            file_list = build_file_list_from_metadata(metadata)
        else:
            file_list = build_file_list_from_folder()

    except Exception as error:
        print(f"\nError while preparing file list:")
        print(error)
        return

    print(f"\nNumber of audio entries to process: {len(file_list)}")
    print("\nProcessing audio files...\n")

    X_features = []
    y_labels = []

    success_count = 0
    fail_count = 0
    failed_files = []
    missing_files = []

    for index, (audio_path, emotion_name) in enumerate(file_list):
        if emotion_name is None or emotion_name not in LABEL_TO_INDEX:
            fail_count += 1
            failed_files.append({
                "index": index,
                "file": str(audio_path),
                "reason": f"Invalid or unknown emotion label: {emotion_name}",
            })
            continue

        if not audio_path.exists():
            fail_count += 1
            missing_files.append(str(audio_path))
            failed_files.append({
                "index": index,
                "file": str(audio_path),
                "reason": "Audio file missing",
            })
            continue

        try:
            audio = preprocess_audio(audio_path)
            feature_3channel = extract_mfcc_3channel(audio)
            label_index = LABEL_TO_INDEX[emotion_name]

            X_features.append(feature_3channel)
            y_labels.append(label_index)

            success_count += 1

        except Exception as error:
            fail_count += 1
            failed_files.append({
                "index": index,
                "file": str(audio_path),
                "reason": str(error),
            })

    if len(X_features) == 0:
        print("\nNo files were processed successfully.")
        print("Please check the dataset folder, metadata.csv, and audio file paths.")
        return

    X_features = np.array(X_features, dtype=np.float32)
    y_labels = np.array(y_labels, dtype=np.int64)
    label_classes = np.array(TARGET_EMOTIONS)

    print("\n" + "=" * 70)
    print("Feature extraction completed.")
    print("=" * 70)

    print(f"\nSucceeded files: {success_count}")
    print(f"Failed files: {fail_count}")

    print(f"\nX feature shape: {X_features.shape}")
    print(f"y label shape: {y_labels.shape}")
    print(f"label classes shape: {label_classes.shape}")

    print("\nCNN input shape later will be:")
    print(f"({N_MFCC}, {EXPECTED_TIME_STEPS}, 3) for each sample")
    print(f"{X_features.shape} for the full dataset")

    print("\nLabel mapping:")
    for index, emotion in INDEX_TO_LABEL.items():
        print(f"{index}: {emotion}")

    print("\nClass distribution:")
    label_counts = Counter(y_labels)

    for label_index in sorted(label_counts.keys()):
        emotion_name = INDEX_TO_LABEL[label_index]
        count = label_counts[label_index]
        print(f"{label_index} - {emotion_name}: {count}")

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

    print("\nSaving NumPy files...")

    np.save(X_OUTPUT_PATH, X_features)
    np.save(Y_OUTPUT_PATH, y_labels)
    np.save(CLASSES_OUTPUT_PATH, label_classes)

    print("\nSaved files:")
    print(f"X 3-channel features: {X_OUTPUT_PATH}")
    print(f"y labels: {Y_OUTPUT_PATH}")
    print(f"label classes: {CLASSES_OUTPUT_PATH}")

    verify_saved_files()


# ============================================================
# Verification
# ============================================================

def verify_saved_files() -> None:
    """
    Verify saved NumPy files.
    """

    print("\n" + "=" * 70)
    print("Verification")
    print("=" * 70)

    required_files = [
        X_OUTPUT_PATH,
        Y_OUTPUT_PATH,
        CLASSES_OUTPUT_PATH,
    ]

    for file_path in required_files:
        if not file_path.exists():
            print(f"Error: Missing saved file: {file_path}")
            return

    try:
        X = np.load(X_OUTPUT_PATH)
        y = np.load(Y_OUTPUT_PATH)
        classes = np.load(CLASSES_OUTPUT_PATH, allow_pickle=True)
    except Exception as error:
        print("Error loading saved NumPy files.")
        print(error)
        return

    print("\nLoaded saved NumPy files successfully.")

    print(f"X_mfcc_3channel shape: {X.shape}")
    print(f"y_labels shape: {y.shape}")
    print(f"label_classes shape: {classes.shape}")

    expected_sample_shape = (N_MFCC, EXPECTED_TIME_STEPS, 3)

    if X.ndim != 4:
        print("Error: X should have 4 dimensions: (samples, n_mfcc, time_steps, channels)")
        return

    if X.shape[1:] != expected_sample_shape:
        print(f"Error: Expected sample shape {expected_sample_shape}, got {X.shape[1:]}")
        return

    if len(X) != len(y):
        print("Error: Number of feature samples does not match number of labels.")
        return

    if np.isnan(X).any():
        print("Error: NaN values found in X_mfcc_3channel.npy")
        return

    if not np.isfinite(X).all():
        print("Error: Infinite or invalid values found in X_mfcc_3channel.npy")
        return

    unique_labels = np.unique(y)

    if len(unique_labels) != len(TARGET_EMOTIONS):
        print(
            f"Warning: Expected {len(TARGET_EMOTIONS)} classes, "
            f"but found {len(unique_labels)} classes."
        )
        print(f"Found labels: {unique_labels}")
    else:
        print(f"Labels contain {len(TARGET_EMOTIONS)} classes.")

    print("\nLabel classes:")
    for index, class_name in enumerate(classes):
        print(f"{index}: {class_name}")

    print("\nVerification completed successfully.")
    print("Improved Phase 4 features are ready for Step 5 CNN retraining.")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    process_dataset()