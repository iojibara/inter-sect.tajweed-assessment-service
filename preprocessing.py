"""
preprocessing.py

Loads an audio file and prepares it for the rest of the pipeline:
mono-downmix, resample to a consistent rate, trim leading/trailing
silence, and normalize volume. Every module downstream (dtw_align,
rules/madd, rules/qalqalah) assumes it's working with audio that's
already been through this.
"""

import numpy as np
import librosa

TARGET_SR = 16000


def preprocess(path: str, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """
    path: path to any audio file librosa/soundfile can read (wav, mp3, etc.)
    Returns (y, sr): mono float32 samples at target_sr, silence-trimmed,
        peak-normalized to avoid one recording being systematically
        louder/quieter biasing the energy-based rule checks.
    """
    y, sr = librosa.load(path, sr=target_sr, mono=True)

    # Trim leading/trailing silence (top_db is how many dB below the
    # signal's peak counts as "silence" — 30 is a reasonable default for
    # recitation recordings with normal room noise).
    y_trimmed, _ = librosa.effects.trim(y, top_db=30)
    if len(y_trimmed) == 0:
        # Entire clip was below the silence threshold (e.g. near-empty
        # recording) — fall back to the untrimmed signal so callers get
        # something rather than a zero-length array.
        y_trimmed = y

    # Peak-normalize so two recordings at different input gains are
    # comparable; guard against a silent/zero clip.
    peak = np.max(np.abs(y_trimmed))
    if peak > 1e-6:
        y_trimmed = y_trimmed / peak * 0.95

    return y_trimmed.astype(np.float32), sr
