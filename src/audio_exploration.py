
from pathlib import Path

import numpy as np
import librosa


def load_audio_fixed(path, sr=16000, duration=3.0):
    """
    Load an audio file, convert it to mono, resample it, and pad/trim it.

    Parameters:
        path: str or Path
            Path to the audio file.
        sr: int
            Target sampling rate.
        duration: float
            Target duration in seconds.

    Returns:
        y: np.ndarray
            Audio waveform with fixed length.
        sr: int
            Sampling rate.
    """
    path = Path(path)

    y, sr = librosa.load(path, sr=sr, mono=True)

    target_length = int(sr * duration)

    if len(y) < target_length:
        padding = target_length - len(y)
        y = np.pad(y, (0, padding), mode="constant")
    else:
        y = y[:target_length]

    return y, sr


def compute_mfcc(y, sr=16000, n_mfcc=40, n_fft=1024, hop_length=512):
    """
    Compute MFCC features from an audio waveform.

    Parameters:
        y: np.ndarray
            Audio waveform.
        sr: int
            Sampling rate.
        n_mfcc: int
            Number of MFCC coefficients.
        n_fft: int
            FFT window size.
        hop_length: int
            Number of samples between frames.

    Returns:
        mfcc: np.ndarray
            MFCC feature matrix.
    """
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length
    )

    return mfcc


def compute_spectrogram_db(y, n_fft=1024, hop_length=512):
    """
    Compute a decibel-scaled spectrogram from an audio waveform.

    Parameters:
        y: np.ndarray
            Audio waveform.
        n_fft: int
            FFT window size.
        hop_length: int
            Number of samples between frames.

    Returns:
        spectrogram_db: np.ndarray
            Decibel-scaled spectrogram.
    """
    stft = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(stft)
    spectrogram_db = librosa.amplitude_to_db(magnitude, ref=np.max)

    return spectrogram_db