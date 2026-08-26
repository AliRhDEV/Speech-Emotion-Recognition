"""
Future purpose:
Load the RAVDESS audio files, extract MFCC features, encode emotion labels,
and prepare train/test data for ML and DL models.

Step 1 status:
Placeholder only. No preprocessing logic is implemented yet.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import librosa


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_ROOT / "dataset" / "RAVDESS"
OUTPUT_CSV = PROJECT_ROOT / "dataset" / "metadata.csv"


# ---------------------------------------------------------
# RAVDESS filename mappings
# ---------------------------------------------------------
MODALITY_MAP = {
    "01": "Full-AV",
    "02": "Video-only",
    "03": "Audio-only"
}

VOCAL_CHANNEL_MAP = {
    "01": "Speech",
    "02": "Song"
}

EMOTION_MAP = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fearful",
    "07": "Disgust",
    "08": "Surprised"
}

INTENSITY_MAP = {
    "01": "Normal",
    "02": "Strong"
}

STATEMENT_MAP = {
    "01": "Kids are talking by the door",
    "02": "Dogs are sitting by the door"
}

REPETITION_MAP = {
    "01": "First repetition",
    "02": "Second repetition"
}


def get_actor_gender(actor_number: int) -> str:
    """
    In RAVDESS:
    Odd actor numbers are male.
    Even actor numbers are female.
    """
    if actor_number % 2 == 1:
        return "Male"
    return "Female"


def parse_ravdess_filename(file_path: Path) -> dict:
    """
    Parse a RAVDESS filename.

    Example:
    03-01-05-01-02-01-12.wav

    Format:
    modality - vocal_channel - emotion - intensity - statement - repetition - actor
    """

    filename = file_path.stem
    parts = filename.split("-")

    if len(parts) != 7:
        raise ValueError(f"Invalid RAVDESS filename format: {file_path.name}")

    modality_code = parts[0]
    vocal_channel_code = parts[1]
    emotion_code = parts[2]
    intensity_code = parts[3]
    statement_code = parts[4]
    repetition_code = parts[5]
    actor_code = parts[6]

    actor_number = int(actor_code)

    return {
        "file_name": file_path.name,
        "file_path": str(file_path.relative_to(PROJECT_ROOT)),
        "modality_code": modality_code,
        "modality": MODALITY_MAP.get(modality_code, "Unknown"),
        "vocal_channel_code": vocal_channel_code,
        "vocal_channel": VOCAL_CHANNEL_MAP.get(vocal_channel_code, "Unknown"),
        "emotion_code": emotion_code,
        "emotion": EMOTION_MAP.get(emotion_code, "Unknown"),
        "intensity_code": intensity_code,
        "intensity": INTENSITY_MAP.get(intensity_code, "Unknown"),
        "statement_code": statement_code,
        "statement": STATEMENT_MAP.get(statement_code, "Unknown"),
        "repetition_code": repetition_code,
        "repetition": REPETITION_MAP.get(repetition_code, "Unknown"),
        "actor_code": actor_code,
        "actor_number": actor_number,
        "gender": get_actor_gender(actor_number)
    }


def create_metadata() -> pd.DataFrame:
    """
    Scan the RAVDESS dataset folder recursively,
    parse all WAV filenames, and save metadata.csv.
    """

    print("Checking dataset folder...")
    print(f"Dataset path: {DATASET_DIR}")

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_DIR}\n"
            "Please place the RAVDESS files inside dataset/RAVDESS/"
        )

    wav_files = sorted(DATASET_DIR.rglob("*.wav"))

    if len(wav_files) == 0:
        raise FileNotFoundError(
            f"No WAV files found inside: {DATASET_DIR}\n"
            "Make sure you extracted Audio_Speech_Actors_01-24.zip correctly."
        )

    print(f"WAV files found: {len(wav_files)}")

    metadata_rows = []

    for wav_file in wav_files:
        try:
            row = parse_ravdess_filename(wav_file)
            metadata_rows.append(row)
        except ValueError as error:
            print(f"Skipping file: {wav_file.name}")
            print(f"Reason: {error}")

    df = pd.DataFrame(metadata_rows)

    print("\nFirst rows of metadata:")
    print(df.head())

    print("\nNumber of audio files:")
    print(len(df))

    print("\nSamples per emotion:")
    print(df["emotion"].value_counts().sort_index())

    print("\nSamples per gender:")
    print(df["gender"].value_counts())

    print("\nSamples per actor:")
    print(df["actor_number"].value_counts().sort_index())

    expected_emotions = set(EMOTION_MAP.values())
    found_emotions = set(df["emotion"].unique())
    missing_emotions = expected_emotions - found_emotions

    print("\nEmotion check:")
    if len(missing_emotions) == 0:
        print("All 8 target emotions exist in the dataset.")
    else:
        print("Missing emotions:")
        for emotion in sorted(missing_emotions):
            print(f"- {emotion}")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"\nMetadata saved to: {OUTPUT_CSV}")

    return df


if __name__ == "__main__":
    create_metadata()