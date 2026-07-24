"""
rules/qalqalah.py

Qalqalah is an echoing/bouncing vibration on ق ط ب ج د when they carry
a sukoon (no vowel) — most audible at a pause. Detected here as a
simplified acoustic proxy: a dip in energy (the consonant's closure)
followed by a secondary release "bounce" shortly after.

Per the README: this is a simplified proxy tuned against synthetic
tones, NOT validated on real speech, where breathing noise, adjacent
consonants, and recording quality make the energy envelope much
messier. Expect to tune dip_threshold_ratio / bounce_threshold_ratio,
or better, replace this with a trained classifier once you have
labeled real examples.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class QalqalahResult:
    label: str
    detected: bool
    confidence: float  # 0-100
    verdict: str        # "present" | "weak_or_absent"


def _rms_envelope(y: np.ndarray, sr: int, win_ms: float = 15, hop_ms: float = 5) -> np.ndarray:
    win = max(1, int(sr * win_ms / 1000))
    hop = max(1, int(sr * hop_ms / 1000))
    frames = []
    for start in range(0, max(1, len(y) - win), hop):
        chunk = y[start:start + win]
        frames.append(float(np.sqrt(np.mean(chunk ** 2))) if len(chunk) else 0.0)
    return np.array(frames) if frames else np.array([0.0])


def check_qalqalah(audio_slice: np.ndarray, sr: int, label: str,
                    dip_threshold_ratio: float = 0.35,
                    bounce_threshold_ratio: float = 0.55) -> QalqalahResult:
    """
    audio_slice: the raw samples for JUST this segment (already sliced
        by the caller — see assess_student.py).
    sr: sample rate of audio_slice.
    label: the segment label, carried through to the result for
        reporting (not used in the detection logic itself).

    Looks for: energy drops below dip_threshold_ratio * segment peak
    (the consonant's closure), followed — within the rest of the
    segment — by a rise back above bounce_threshold_ratio * segment
    peak (the release bounce). Both conditions must hold in that order.
    """
    if len(audio_slice) < 4:
        return QalqalahResult(label=label, detected=False, confidence=0.0, verdict="weak_or_absent")

    env = _rms_envelope(audio_slice, sr)
    peak = float(np.max(env)) if len(env) else 0.0
    if peak <= 1e-8:
        return QalqalahResult(label=label, detected=False, confidence=0.0, verdict="weak_or_absent")

    env_norm = env / peak
    dip_thr = dip_threshold_ratio
    bounce_thr = bounce_threshold_ratio

    dip_idx = None
    for i, v in enumerate(env_norm):
        if v <= dip_thr:
            dip_idx = i
            break

    if dip_idx is None:
        return QalqalahResult(label=label, detected=False, confidence=0.0, verdict="weak_or_absent")

    bounce_idx = None
    bounce_val = 0.0
    for i in range(dip_idx + 1, len(env_norm)):
        if env_norm[i] > bounce_val:
            bounce_val = env_norm[i]
            bounce_idx = i

    detected = bool(bounce_idx is not None and bounce_val >= bounce_thr)

    # Confidence: how far the bounce rose above the dip, scaled 0-100,
    # rewarding a clearer dip-then-bounce shape rather than just a flat
    # or noisy envelope.
    dip_val = env_norm[dip_idx]
    rise = max(0.0, bounce_val - dip_val)
    confidence = min(100.0, 100.0 * rise / max(1e-6, 1 - dip_thr))

    return QalqalahResult(
        label=label,
        detected=detected,
        confidence=round(confidence, 1),
        verdict="present" if detected else "weak_or_absent",
    )
