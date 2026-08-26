from pathlib import Path
import pandas as pd


LABEL_TO_ID = {
    "Neutral": 0,
    "Calm": 1,
    "Happy": 2,
    "Sad": 3,
    "Angry": 4,
    "Fearful": 5,
    "Disgust": 6,
    "Surprised": 7,
}

ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}


RAVDESS_EMOTION_MAP = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fearful",
    "07": "Disgust",
    "08": "Surprised",
}


CREMAD_EMOTION_MAP = {
    "ANG": "Angry",
    "DIS": "Disgust",
    "FEA": "Fearful",
    "HAP": "Happy",
    "NEU": "Neutral",
    "SAD": "Sad",
}


def find_project_root():
    current = Path.cwd().resolve()

    for path in [current] + list(current.parents):
        if (path / "dataset").exists():
            return path

    raise FileNotFoundError(
        "Could not find dataset folder. Run this script from inside your project folder."
    )


def parse_ravdess_file(file_path):
    """
    RAVDESS example:
    03-01-05-01-01-01-01.wav

    parts:
    03 = audio-only modality
    01 = speech channel
    05 = angry emotion
    last part = actor ID
    """
    parts = file_path.stem.split("-")

    if len(parts) < 7:
        return None

    vocal_channel = parts[1]
    emotion_code = parts[2]
    actor_id = parts[6]

    # Keep speech only, not song.
    if vocal_channel != "01":
        return None

    emotion = RAVDESS_EMOTION_MAP.get(emotion_code)

    if emotion is None:
        return None

    return {
        "source_dataset": "RAVDESS",
        "file_name": file_path.name,
        "file_path": str(file_path.resolve()),
        "emotion": emotion,
        "label": LABEL_TO_ID[emotion],
        "speaker_id": f"RAVDESS_Actor_{actor_id}",
        "source_label": emotion_code,
    }


def parse_cremad_file(file_path):
    """
    CREMA-D example:
    1001_DFA_ANG_XX.wav

    parts:
    1001 = actor ID
    DFA = sentence
    ANG = emotion
    XX = intensity
    """
    parts = file_path.stem.split("_")

    if len(parts) < 3:
        return None

    actor_id = parts[0]
    emotion_code = parts[2].upper()

    emotion = CREMAD_EMOTION_MAP.get(emotion_code)

    if emotion is None:
        return None

    return {
        "source_dataset": "CREMA-D",
        "file_name": file_path.name,
        "file_path": str(file_path.resolve()),
        "emotion": emotion,
        "label": LABEL_TO_ID[emotion],
        "speaker_id": f"CREMA-D_Actor_{actor_id}",
        "source_label": emotion_code,
    }


def parse_tess_file(file_path):
    """
    TESS is commonly organized by folders such as:
    OAF_angry
    YAF_happy
    OAF_Pleasant_surprise

    We check both the parent folder and filename.
    """
    text = f"{file_path.parent.name}_{file_path.stem}".lower()
    text = text.replace("-", "_").replace(" ", "_")

    if "pleasant_surprise" in text or "_ps" in text or text.endswith("ps"):
        emotion = "Surprised"
    elif "angry" in text or "anger" in text:
        emotion = "Angry"
    elif "disgust" in text:
        emotion = "Disgust"
    elif "fear" in text:
        emotion = "Fearful"
    elif "happy" in text or "happiness" in text:
        emotion = "Happy"
    elif "neutral" in text:
        emotion = "Neutral"
    elif "sad" in text or "sadness" in text:
        emotion = "Sad"
    else:
        return None

    upper_name = file_path.name.upper()
    upper_parent = file_path.parent.name.upper()

    if "OAF" in upper_name or "OAF" in upper_parent:
        speaker_id = "TESS_OAF"
    elif "YAF" in upper_name or "YAF" in upper_parent:
        speaker_id = "TESS_YAF"
    else:
        speaker_id = "TESS_UnknownSpeaker"

    return {
        "source_dataset": "TESS",
        "file_name": file_path.name,
        "file_path": str(file_path.resolve()),
        "emotion": emotion,
        "label": LABEL_TO_ID[emotion],
        "speaker_id": speaker_id,
        "source_label": file_path.parent.name,
    }


def collect_dataset_files(dataset_dir, parser_function, dataset_name):
    rows = []

    if not dataset_dir.exists():
        print(f"WARNING: {dataset_name} folder not found: {dataset_dir}")
        return rows

    wav_files = sorted(dataset_dir.rglob("*.wav"))

    print(f"\nScanning {dataset_name}...")
    print(f"Folder: {dataset_dir}")
    print(f"WAV files found: {len(wav_files)}")

    skipped = 0

    for file_path in wav_files:
        parsed = parser_function(file_path)

        if parsed is None:
            skipped += 1
            continue

        rows.append(parsed)

    print(f"Accepted files: {len(rows)}")
    print(f"Skipped files: {skipped}")

    return rows


def main():
    print("=" * 70)
    print("Phase 10: Build Combined Metadata")
    print("=" * 70)

    project_root = find_project_root()
    print(f"Project root: {project_root}")

    dataset_dir = project_root / "dataset"
    output_dir = project_root / "dataset_combined"
    output_dir.mkdir(parents=True, exist_ok=True)

    ravdess_dir = dataset_dir / "RAVDESS"
    cremad_dir = dataset_dir / "CREMA-D"
    tess_dir = dataset_dir / "TESS"

    all_rows = []

    all_rows.extend(
        collect_dataset_files(
            ravdess_dir,
            parse_ravdess_file,
            "RAVDESS"
        )
    )

    all_rows.extend(
        collect_dataset_files(
            cremad_dir,
            parse_cremad_file,
            "CREMA-D"
        )
    )

    all_rows.extend(
        collect_dataset_files(
            tess_dir,
            parse_tess_file,
            "TESS"
        )
    )

    if not all_rows:
        raise RuntimeError(
            "No audio files were found. Check that RAVDESS, CREMA-D, and TESS are inside the dataset folder."
        )

    metadata = pd.DataFrame(all_rows)

    metadata = metadata[
        [
            "source_dataset",
            "file_name",
            "file_path",
            "emotion",
            "label",
            "speaker_id",
            "source_label",
        ]
    ]

    output_path = output_dir / "combined_metadata.csv"
    metadata.to_csv(output_path, index=False)

    print("\n" + "=" * 70)
    print("Combined Metadata Created")
    print("=" * 70)
    print(f"Saved to: {output_path}")
    print(f"Total accepted audio files: {len(metadata)}")

    print("\nCounts by dataset:")
    print(metadata["source_dataset"].value_counts())

    print("\nCounts by emotion:")
    print(metadata["emotion"].value_counts().reindex(LABEL_TO_ID.keys(), fill_value=0))

    print("\nCounts by label ID:")
    print(metadata["label"].value_counts().sort_index())

    missing_classes = []
    for emotion in LABEL_TO_ID:
        count = int((metadata["emotion"] == emotion).sum())
        if count == 0:
            missing_classes.append(emotion)

    if missing_classes:
        print("\nWARNING: These classes have 0 samples:")
        print(missing_classes)
    else:
        print("\nAll 8 emotion classes are present.")

    print("\nImportant:")
    print("Calm will probably have fewer samples because CREMA-D and TESS do not include Calm.")
    print("We will handle this later using class weights during training.")


if __name__ == "__main__":
    main()