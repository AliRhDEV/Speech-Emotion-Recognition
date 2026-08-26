from pathlib import Path
import shutil

import librosa
import soundfile as sf


# ============================================================
# SETTINGS
# ============================================================
SAMPLE_RATE = 16000
DURATION = 3.0
TARGET_LENGTH = int(SAMPLE_RATE * DURATION)

SAMPLES_PER_EMOTION = 5

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAVDESS_DIR = PROJECT_ROOT / "dataset" / "RAVDESS"
OUTPUT_DIR = PROJECT_ROOT / "demo_test_dataset"


EMOTION_MAP = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fearful",
    "07": "Disgust",
    "08": "Surprised",
}


def fix_audio_length(audio):
    """
    Makes the audio exactly 3 seconds:
    - Pads with silence if shorter
    - Trims if longer
    """
    if len(audio) < TARGET_LENGTH:
        padding = TARGET_LENGTH - len(audio)
        audio = librosa.util.fix_length(audio, size=TARGET_LENGTH)
    else:
        audio = audio[:TARGET_LENGTH]

    return audio


def get_emotion_from_filename(file_path):
    """
    RAVDESS filename example:
    03-01-05-01-01-01-01.wav

    The emotion code is the third part:
    05 = Angry
    """
    parts = file_path.stem.split("-")

    if len(parts) < 3:
        return None

    emotion_code = parts[2]
    return EMOTION_MAP.get(emotion_code)


def create_demo_dataset():
    if not RAVDESS_DIR.exists():
        raise FileNotFoundError(f"RAVDESS folder not found: {RAVDESS_DIR}")

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for emotion in EMOTION_MAP.values():
        (OUTPUT_DIR / emotion).mkdir(parents=True, exist_ok=True)

    wav_files = sorted(RAVDESS_DIR.rglob("*.wav"))

    emotion_counts = {emotion: 0 for emotion in EMOTION_MAP.values()}

    print("=" * 70)
    print("Creating demo test dataset")
    print("=" * 70)
    print(f"Input folder:  {RAVDESS_DIR}")
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"Sample rate:   {SAMPLE_RATE} Hz")
    print(f"Duration:      {DURATION} seconds")
    print(f"Samples/file:  {TARGET_LENGTH}")
    print(f"Files/emotion: {SAMPLES_PER_EMOTION}")
    print()

    for wav_path in wav_files:
        emotion = get_emotion_from_filename(wav_path)

        if emotion is None:
            continue

        if emotion_counts[emotion] >= SAMPLES_PER_EMOTION:
            continue

        try:
            audio, sr = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
            audio = fix_audio_length(audio)

            emotion_counts[emotion] += 1

            output_name = f"{emotion}_{emotion_counts[emotion]:02d}.wav"
            output_path = OUTPUT_DIR / emotion / output_name

            sf.write(output_path, audio, SAMPLE_RATE)

            print(f"Saved: {output_path.relative_to(PROJECT_ROOT)}")

        except Exception as e:
            print(f"Failed: {wav_path}")
            print(e)

    print()
    print("=" * 70)
    print("Demo dataset creation completed")
    print("=" * 70)

    for emotion, count in emotion_counts.items():
        print(f"{emotion}: {count} files")

    missing = [
        emotion for emotion, count in emotion_counts.items()
        if count < SAMPLES_PER_EMOTION
    ]

    if missing:
        print()
        print("WARNING: Some emotions have fewer files than expected:")
        for emotion in missing:
            print(f"- {emotion}")
    else:
        print()
        print("All 8 emotion folders were created successfully.")


if __name__ == "__main__":
    create_demo_dataset()