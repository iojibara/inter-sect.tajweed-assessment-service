"""
alignment.py

Defines the Segment data structure used throughout the pipeline, plus
two ways to get segments out of raw audio:

  - EnergySegmenter: real, runs now. Finds word-like chunks by detecting
    silence gaps in the energy envelope. Order-based (Nth gap -> Nth
    word), so it's most useful as a rough segmenter for audio you don't
    already have reference timing for — NOT what assess_student.py uses
    for the student recording (that uses dtw_align.py instead, anchored
    to Al-Hussary's KNOWN word timing from quran-align, which is more
    reliable than re-detecting segments independently on both sides).

  - ModelAligner: documented hook, NOT implemented. Swap this in if you
    want true forced-alignment / ASR-based segmentation instead of
    energy gaps — e.g. tarteel-ai/whisper-base-ar-quran for transcription
    or a wav2vec2 phonetic CTC model + ctc-segmentation for forced
    alignment to the known ayah text. Needs internet access to Hugging
    Face at least once (to download model weights); this repo's own
    sandbox didn't have that, so this is left as a stub — see the
    docstring below for what to fill in.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Segment:
    start: float  # seconds
    end: float    # seconds
    label: str

    @property
    def duration(self) -> float:
        return self.end - self.start


class EnergySegmenter:
    """
    Splits audio into segments by finding gaps (silence) in its
    short-time energy envelope. Real, runs now, no model download.

    Limitation (see README): this only knows WHERE gaps are, not WHAT
    word is in each resulting chunk. It maps the Nth detected segment to
    the Nth expected label — if someone pauses mid-word, or a plosive
    consonant gets misread as a gap, every segment after that point is
    misaligned. Use dtw_align.align_segments_to_target instead whenever
    you already have known reference timing to anchor to.
    """

    def __init__(self, frame_length: int = 2048, hop_length: int = 512,
                 top_db_gap: float = 30.0, min_gap_sec: float = 0.05,
                 min_segment_sec: float = 0.05):
        self.frame_length = frame_length
        self.hop_length = hop_length
        self.top_db_gap = top_db_gap
        self.min_gap_sec = min_gap_sec
        self.min_segment_sec = min_segment_sec

    def segment(self, y: np.ndarray, sr: int) -> list[Segment]:
        import librosa

        rms = librosa.feature.rms(y=y, frame_length=self.frame_length,
                                   hop_length=self.hop_length)[0]
        rms_db = librosa.amplitude_to_db(rms, ref=np.max)
        voiced = rms_db > -self.top_db_gap

        times = librosa.frames_to_time(np.arange(len(voiced)), sr=sr,
                                        hop_length=self.hop_length)

        segments = []
        seg_start = None
        for i, v in enumerate(voiced):
            if v:
                if seg_start is None:
                    seg_start = times[i]
            else:
                if seg_start is not None:
                    seg_end = times[i]
                    if seg_end - seg_start >= self.min_segment_sec:
                        segments.append(Segment(seg_start, seg_end, f"seg{len(segments)}"))
                    seg_start = None
        if seg_start is not None:
            seg_end = times[-1] if len(times) else seg_start
            if seg_end - seg_start >= self.min_segment_sec:
                segments.append(Segment(seg_start, seg_end, f"seg{len(segments)}"))

        return segments


class ModelAligner:
    """
    NOT IMPLEMENTED — documented hook only.

    Intended interface (match EnergySegmenter's shape so it's a drop-in
    replacement):

        def segment(self, y: np.ndarray, sr: int, expected_text: str) -> list[Segment]

    To implement for real:
      1. Forced alignment (recommended): a wav2vec2 CTC acoustic model
         + the `ctc-segmentation` package, given expected_text (the
         known ayah), returns per-word timestamps directly — this is
         the "real" way to solve what EnergySegmenter approximates.
      2. ASR + fuzzy text matching (fallback): transcribe with
         tarteel-ai/whisper-base-ar-quran, then align the transcription
         to expected_text with a sequence-matching algorithm (e.g.
         difflib or a Quran-specific matcher) to recover word timing.

    Both need model weights from Hugging Face at least once. Cache
    them locally after the first download so the microservice doesn't
    need network access to Hugging Face on every request.
    """

    def segment(self, y: np.ndarray, sr: int, expected_text: str) -> list[Segment]:
        raise NotImplementedError(
            "ModelAligner is a documented hook, not a working implementation. "
            "See this class's docstring for what to wire in."
        )
