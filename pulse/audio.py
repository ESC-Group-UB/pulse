"""Acoustic features from the microphone audio (notebook 05).

PULSE fuses tongue movement with *sound*. This module computes the standard
hand-crafted speech features the paper uses, all from the ``.wav``:

  MFCCs (13) + their 1st/2nd time-derivatives (deltas)  -> the spectral 'shape' of the sound
  spectral centroid / bandwidth / rolloff / flatness    -> brightness & noisiness
  RMS energy, zero-crossing rate                         -> loudness & frication
  formants F1/F2/F3 (via LPC)                            -> vowel/resonance structure

These are binned into the same 5 time bins as the tongue features so the two
modalities line up. Settings (16 kHz, 10 ms hop, LPC order 14, formants 200-5000 Hz)
match the paper's `notebooks/09_audio_features.py` exactly.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

SAMPLE_RATE = 16000
HOP_LENGTH = 160    # 10 ms  -> 100 feature frames / second
N_FFT = 512         # ~32 ms window
N_MFCC = 13
N_BINS = 5


def mfccs(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """13 MFCCs + 13 deltas + 13 delta-deltas, per frame. ``-> (T, 39)``."""
    import librosa

    m = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC, hop_length=HOP_LENGTH, n_fft=N_FFT)
    return np.vstack([m, librosa.feature.delta(m), librosa.feature.delta(m, order=2)]).T


def spectral(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Spectral centroid, bandwidth, rolloff, flatness, per frame. ``-> (T, 4)``."""
    import librosa

    c = librosa.feature.spectral_centroid(y=audio, sr=sr, hop_length=HOP_LENGTH, n_fft=N_FFT)
    b = librosa.feature.spectral_bandwidth(y=audio, sr=sr, hop_length=HOP_LENGTH, n_fft=N_FFT)
    r = librosa.feature.spectral_rolloff(y=audio, sr=sr, hop_length=HOP_LENGTH, n_fft=N_FFT)
    f = librosa.feature.spectral_flatness(y=audio, hop_length=HOP_LENGTH, n_fft=N_FFT)
    return np.vstack([c, b, r, f]).T


def temporal(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """RMS energy and zero-crossing rate, per frame. ``-> (T, 2)``."""
    import librosa

    rms = librosa.feature.rms(y=audio, hop_length=HOP_LENGTH, frame_length=N_FFT)
    zcr = librosa.feature.zero_crossing_rate(y=audio, hop_length=HOP_LENGTH, frame_length=N_FFT)
    return np.vstack([rms, zcr]).T


def formants(audio: np.ndarray, sr: int = SAMPLE_RATE, order: int = 14) -> np.ndarray:
    """F1, F2, F3 per frame via LPC root-finding. ``-> (T, 3)`` in Hz (NaN if unreliable).

    Standard recipe: pre-emphasis, Hamming window, fit an all-pole (LPC) filter,
    and read the formants off the angles of its roots (200-5000 Hz band).
    """
    import librosa

    n_frames = 1 + (len(audio) - N_FFT) // HOP_LENGTH
    out = np.full((n_frames, 3), np.nan)
    for i in range(n_frames):
        frame = audio[i * HOP_LENGTH : i * HOP_LENGTH + N_FFT]
        win = (lfilter([1, -0.97], 1, frame) * np.hamming(len(frame))).astype(np.float64)
        try:
            a = librosa.lpc(win, order=order)
        except Exception:
            continue
        roots = np.roots(a)
        roots = roots[(np.imag(roots) >= 0) & (np.abs(roots) < 1)]
        if len(roots) == 0:
            continue
        freqs = np.sort(np.arctan2(np.imag(roots), np.real(roots)) * sr / (2 * np.pi))
        freqs = freqs[(freqs > 200) & (freqs < 5000)]
        for k in range(min(3, len(freqs))):
            out[i, k] = freqs[k]
    return out


def all_features(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Concatenate every per-frame audio feature. ``-> (T, 48)``."""
    parts = [mfccs(audio, sr), spectral(audio, sr), temporal(audio, sr), formants(audio, sr)]
    n = min(len(p) for p in parts)
    return np.hstack([p[:n] for p in parts])


FEATURE_NAMES = (
    [f"mfcc_{i}" for i in range(13)]
    + [f"delta_mfcc_{i}" for i in range(13)]
    + [f"delta2_mfcc_{i}" for i in range(13)]
    + ["spectral_centroid", "spectral_bandwidth", "spectral_rolloff", "spectral_flatness"]
    + ["rms_energy", "zero_crossing_rate", "F1", "F2", "F3"]
)
