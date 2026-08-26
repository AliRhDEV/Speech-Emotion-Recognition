import sounddevice as sd
import soundfile as sf
import numpy as np
import os
import sys

SAMPLE_RATE = 16000
DURATION = 3  # seconds
OUTPUT_PATH = "recorded_audio/live_recording.wav"


def record_audio():
    try:
        print("Recording for 3 seconds...")

        audio = sd.rec(
            int(DURATION * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype='float32'
        )
        sd.wait()

        print("Recording finished.")

        # Ensure directory exists
        os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

        # Convert to mono if needed
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        sf.write(OUTPUT_PATH, audio, SAMPLE_RATE)

        print(f"Saved recording to: {OUTPUT_PATH}")

        return OUTPUT_PATH

    except Exception as e:
        print("\nERROR: Failed to record audio.")
        print("Possible causes:")
        print("- Microphone not detected")
        print("- Permission denied")
        print("- sounddevice issue")
        print(f"Details: {e}")
        sys.exit(1)


if __name__ == "__main__":
    record_audio()