from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset" / "RAVDESS"
METADATA_PATH = PROJECT_ROOT / "dataset" / "metadata.csv"

print("Checking dataset path...")
print(DATASET_DIR)

if DATASET_DIR.exists():
    print("Dataset folder exists.")
else:
    print("Dataset folder does NOT exist.")

wav_files = list(DATASET_DIR.rglob("*.wav"))

print(f"\nNumber of WAV files found: {len(wav_files)}")

if len(wav_files) > 0:
    sample_file = wav_files[0]
    print(f"\nSample WAV file: {sample_file.name}")

    parts = sample_file.stem.split("-")
    print(f"Filename parts: {parts}")

    if len(parts) == 7:
        emotion_code = parts[2]
        actor_number = int(parts[6])

        emotion_map = {
            "01": "Neutral",
            "02": "Calm",
            "03": "Happy",
            "04": "Sad",
            "05": "Angry",
            "06": "Fearful",
            "07": "Disgust",
            "08": "Surprised"
        }

        gender = "Male" if actor_number % 2 == 1 else "Female"

        print(f"Extracted emotion code: {emotion_code}")
        print(f"Extracted emotion label: {emotion_map.get(emotion_code)}")
        print(f"Extracted actor number: {actor_number}")
        print(f"Extracted gender: {gender}")
    else:
        print("Filename does not match the RAVDESS format.")

print("\nChecking metadata.csv...")

if METADATA_PATH.exists():
    print("metadata.csv exists.")

    df = pd.read_csv(METADATA_PATH)
    print("\nFirst rows:")
    print(df.head())

    print("\nMetadata shape:")
    print(df.shape)
else:
    print("metadata.csv does NOT exist. Run: python src/preprocess.py")
    