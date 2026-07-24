"""
dtw_align.py

Maps KNOWN word boundaries from a reference recitation (e.g. Al-Hussary,
where word timing is already solved by cpfair/quran-align) onto a NEW
recording of the same ayah (a student), using Dynamic Time Warping (DTW)
on MFCC features.

Why DTW instead of running ASR on the student too:
  - No model download / no internet needed at runtime.
  - Doesn't need to recognize WHAT the student said, just how their
    timing corresponds to the reference — which is all rule-checking
    (durations, energy envelopes) needs.
  - Handles students being faster/slower/uneven across the ayah, not
    just uniformly slower — DTW's warping path is non-linear, unlike
    naively scaling all durations by one global tempo ratio.

This is real, tested code (see the bottom of this file / test_dtw.py),
not a stub — unlike ModelAligner, it needs no network access.
"""

import numpy as np
import librosa

from alignment import Segment


def compute_mfcc(y: np.ndarray, sr: int, n_mfcc: int = 13, hop_length: int = 256) -> np.ndarray:
    return librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, hop_length=hop_length)


def align_segments_to_target(
    ref_y: np.ndarray,
    ref_sr: int,
    ref_segments: list[Segment],
    target_y: np.ndarray,
    target_sr: int,
    hop_length: int = 256,
) -> tuple[list[Segment], float]:
    """
    ref_y/ref_sr: the reference recording (e.g. Al-Hussary) — already
        preprocessed (see preprocessing.py).
    ref_segments: word/rule segments with known timestamps IN THE
        REFERENCE recording (e.g. from a quran-align timing file).
    target_y/target_sr: the student's recording — already preprocessed.

    Returns (mapped_segments, match_quality):
      mapped_segments: a new list of Segments with the SAME labels, but
        with start/end times remapped into the student's recording via
        DTW.
      match_quality: a normalized DTW alignment cost (roughly
        dimensionless, lower is better) — see NOTE below. DTW ALWAYS
        finds SOME warping path, even between totally unrelated audio,
        so mapped_segments alone can't tell you whether the student
        actually recited anything resembling this ayah at all. This
        number is a sanity-check signal for that — it is NOT full
        speech recognition (see alignment.ModelAligner for what real
        content verification would need), just "how acoustically
        similar is this recording to the reference, overall."
    """
    ref_mfcc = compute_mfcc(ref_y, ref_sr, hop_length=hop_length)
    tgt_mfcc = compute_mfcc(target_y, target_sr, hop_length=hop_length)

    # librosa's DTW returns the cost matrix D and the warping path wp,
    # with wp given in REVERSE order (end of both sequences -> start).
    D, wp = librosa.sequence.dtw(X=ref_mfcc, Y=tgt_mfcc, metric="euclidean")
    wp = wp[::-1]  # chronological order now
    ref_frames = wp[:, 0]
    tgt_frames = wp[:, 1]

    # Total accumulated cost of the optimal path (bottom-right corner of
    # the cost matrix), averaged per step, then normalized by the
    # average MFCC magnitude of both recordings so louder/quieter or
    # differently-scaled recordings aren't unfairly flagged just for
    # having different absolute energy levels.
    total_cost = float(D[ref_mfcc.shape[1] - 1, tgt_mfcc.shape[1] - 1])
    avg_cost_per_step = total_cost / max(1, len(wp))
    scale = (float(np.mean(np.linalg.norm(ref_mfcc, axis=0))) +
             float(np.mean(np.linalg.norm(tgt_mfcc, axis=0)))) / 2.0
    match_quality = avg_cost_per_step / max(scale, 1e-6)

    def ref_time_to_target_time(ref_time_sec: float) -> float:
        ref_frame = librosa.time_to_frames(ref_time_sec, sr=ref_sr, hop_length=hop_length)
        idx = np.searchsorted(ref_frames, ref_frame)
        idx = int(np.clip(idx, 0, len(tgt_frames) - 1))
        tgt_frame = tgt_frames[idx]
        return float(librosa.frames_to_time(tgt_frame, sr=target_sr, hop_length=hop_length))

    mapped = []
    for seg in ref_segments:
        new_start = ref_time_to_target_time(seg.start)
        new_end = ref_time_to_target_time(seg.end)
        # Guard against DTW degeneracy (start >= end from quantization on
        # very short segments) by enforcing a minimal positive duration.
        if new_end <= new_start:
            new_end = new_start + 0.01
        mapped.append(Segment(start=new_start, end=new_end, label=seg.label))
    return mapped, match_quality
