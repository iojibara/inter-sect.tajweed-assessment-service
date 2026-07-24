"""
rules/madd.py

Checks whether an elongated vowel (madd) was held for the expected
number of "counts" (harakat).

Calibration approach (tempo-ratio against Al-Hussary's own performance):
    A count isn't an absolute duration -- it scales with the reciter's
    own tempo. The natural idea is "measure this reciter's own baseline
    (non-elongated) pace, and use that as the '1 count' yardstick." An
    earlier version of this file did exactly that, using a baseline
    WORD's whole duration as "1 count" -- wrong, since e.g. "بِسْمِ" is
    ~2 harakat, not 1. Fixing that (estimate_harakah_count() below)
    exposed something more fundamental: even applied to AL-HUSSARY'S OWN
    real recitation, "seconds per baseline-pace count" does NOT predict
    his own madd durations. His actual measured pace during elongation
    is roughly 2-3x slower per count than his baseline speaking pace --
    reciters genuinely slow down and hold elongated vowels deliberately,
    they don't just repeat a normal-speed vowel N times.

    So instead of reconstructing an abstract "seconds per count" from
    baseline words and hoping it transfers to elongation, this compares
    the student directly against AL-HUSSARY'S OWN MADD DURATION for this
    exact segment (which by construction correctly represents
    expected_counts, since it's the reference performance) -- scaled by
    how much faster/slower the student paces their BASELINE words
    relative to Al-Hussary's baseline pace in the same ayah. That's
    "like-for-like" tempo comparison (baseline-to-baseline), applied to
    Al-Hussary's own ground-truth madd timing, rather than trying to
    derive a universal count-duration from scratch.

estimate_harakah_count() / estimate_baseline_count_duration() are kept
as a documented fallback for contexts with no reference recitation to
scale against (e.g. comparing two arbitrary non-Hussary recordings) --
in the main assess_student.py pipeline, the tempo-ratio path is used.
"""

import math
from dataclasses import dataclass

from alignment import Segment


@dataclass
class MaddResult:
    verdict: str        # "correct" | "too_short" | "too_long"
    score: float         # 0-100
    expected_counts: float
    measured_counts: float


# ---------------------------------------------------------------------------
# Primary calibration: tempo ratio against Al-Hussary's own performance.
# ---------------------------------------------------------------------------

def estimate_tempo_ratio(student_baseline_segments: list[Segment],
                          reference_baseline_segments: list[Segment]) -> float:
    """
    Both lists must be the SAME baseline segments, in the SAME order --
    student_baseline_segments already DTW-mapped onto the student's
    timeline, reference_baseline_segments Al-Hussary's own timing for
    those exact same words (straight from the spec).

    Returns the median of (student_duration / reference_duration) across
    all paired baseline segments: how much slower (>1) or faster (<1)
    the student paces their baseline (non-elongated) words relative to
    Al-Hussary, in this ayah. Median so one mis-segmented word doesn't
    skew the whole calibration.
    """
    ratios = [
        s.duration / r.duration
        for s, r in zip(student_baseline_segments, reference_baseline_segments)
        if r.duration > 0 and s.duration > 0
    ]
    if not ratios:
        return 1.0  # no baseline data at all -- assume same tempo as Al-Hussary

    ratios.sort()
    mid = len(ratios) // 2
    if len(ratios) % 2 == 1:
        return ratios[mid]
    return (ratios[mid - 1] + ratios[mid]) / 2.0


def check_madd(segment: Segment, expected_counts: float,
               reference_segment: Segment | None = None,
               tempo_ratio: float | None = None,
               baseline_count_duration: float | None = None,
               tolerance_ratio: float = 0.35) -> MaddResult:
    """
    segment: the (DTW-mapped, i.e. already in the student's own
        timeline) madd segment to check.
    expected_counts: from the spec (2, 4, 5, or 6 harakat depending on
        madd type -- see reference_builder.MADD_HARAKAT_COUNTS).

    Preferred calibration (pass BOTH of these):
      reference_segment: Al-Hussary's OWN segment for this exact madd
          (from the spec's start_ms/end_ms) -- his real, correct
          duration for `expected_counts` counts.
      tempo_ratio: from estimate_tempo_ratio() on this same recording's
          baseline segments -- how much slower/faster this student
          paces baseline words relative to Al-Hussary.
      Expected student duration = reference_segment.duration * tempo_ratio.

    Legacy fallback (only used if reference_segment/tempo_ratio aren't
    given -- e.g. no Al-Hussary reference is available at all):
      baseline_count_duration: seconds-per-count from
          estimate_baseline_count_duration(). Known to be a weaker
          approximation -- see module docstring.

    tolerance_ratio: how far off (as a fraction of the expected value)
        counts as "close enough" to score ~100. Wider than you might
        expect on purpose -- natural speech doesn't hit exact multiples,
        and DTW/segmentation timing has its own slop.

    Note on madd_246 (al-Aarid/al-Leen): this rule genuinely allows
    2, 4, OR 6 harakat depending on context the tajweed dataset doesn't
    disambiguate (reference_builder.py defaults to 4). If you're seeing
    lots of "too_short"/"too_long" verdicts specifically on this rule
    type, that's the likely reason.
    """
    if reference_segment is not None and tempo_ratio is not None and reference_segment.duration > 0:
        expected_duration = reference_segment.duration * tempo_ratio
        # measured_counts kept for reporting -- scale expected_counts
        # proportionally to how the actual duration compares to the
        # tempo-adjusted expectation, so it still reads intuitively
        # ("about 1.2 counts") even though duration is the real signal.
        measured_counts = expected_counts * (segment.duration / expected_duration) if expected_duration > 0 else 0.0
        deviation = abs(segment.duration - expected_duration) / max(expected_duration, 1e-6)
        too_short = segment.duration < expected_duration * (1 - tolerance_ratio)
        too_long = segment.duration > expected_duration * (1 + tolerance_ratio)
    else:
        bcd = baseline_count_duration if baseline_count_duration and baseline_count_duration > 0 else 0.15
        measured_counts = segment.duration / bcd
        deviation = abs(measured_counts - expected_counts) / max(expected_counts, 1e-6)
        too_short = measured_counts < expected_counts * (1 - tolerance_ratio)
        too_long = measured_counts > expected_counts * (1 + tolerance_ratio)

    # Smooth exponential falloff: right at tolerance_ratio deviation ~63,
    # decaying gracefully rather than a flat plateau, so "somewhat off"
    # and "very off" recitations are visibly distinguishable.
    score = 100.0 * math.exp(-1.0 * (deviation / tolerance_ratio))

    verdict = "too_short" if too_short else ("too_long" if too_long else "correct")

    return MaddResult(
        verdict=verdict,
        score=round(score, 1),
        expected_counts=expected_counts,
        measured_counts=round(measured_counts, 2),
    )


# ---------------------------------------------------------------------------
# Fallback calibration (no reference recitation available): estimate a
# generic "seconds per count" from this recording's own baseline words,
# using a rough Arabic-syllable heuristic instead of Al-Hussary's timing.
# Known limitation (see module docstring): this does NOT correctly
# predict elongation pacing even when the harakah counting itself is
# accurate, because elongation is recited deliberately slower than
# baseline speech. Prefer the tempo-ratio path above whenever a
# reference recitation is available.
# ---------------------------------------------------------------------------

_FATHA, _DAMMA, _KASRA = "\u064E", "\u064F", "\u0650"
_SHORT_VOWELS = {_FATHA, _DAMMA, _KASRA}
_SUKUN = "\u0652"
_SHADDA = "\u0651"
_TANWIN = {"\u064B", "\u064C", "\u064D"}
_MADD_LETTERS = {"ا", "\u0670", "و", "ي", "\u0649"}

_VOWEL_VARIANTS = {
    "\u0657": _DAMMA,
    "\u065E": _FATHA,
    "\u0656": _KASRA,
}
_NEUTRAL_MARKS = {
    "\u0653", "\u0654", "\u06D6", "\u06DA", "\u06E5", "\u06E6", "\u06ED", "\u06E1",
}
_ARABIC_DIACRITICS = (
    _SHORT_VOWELS | _TANWIN | {_SUKUN, _SHADDA} | set(_VOWEL_VARIANTS) | _NEUTRAL_MARKS
)


def _is_diacritic(ch: str) -> bool:
    return ch in _ARABIC_DIACRITICS


def estimate_harakah_count(word_text: str) -> int:
    """Rough syllable/harakah count for a stretch of Uthmani text --
    see module docstring for why this alone isn't sufficient to
    calibrate elongation timing."""
    count = 0
    chars = list(word_text)
    i = 0
    while i < len(chars):
        ch = chars[i]
        if _is_diacritic(ch) or ch in (" ", "\u0640"):
            i += 1
            continue
        j = i + 1
        marks = []
        while j < len(chars) and _is_diacritic(chars[j]):
            marks.append(chars[j])
            j += 1

        has_shadda = _SHADDA in marks
        has_short_vowel = any(m in _SHORT_VOWELS or m in _VOWEL_VARIANTS for m in marks)
        has_tanwin = any(m in _TANWIN for m in marks)
        is_madd_extension = (ch in _MADD_LETTERS and not marks and count > 0)

        if is_madd_extension:
            count += 1
        elif has_shadda and (has_short_vowel or has_tanwin):
            count += 2
        elif has_short_vowel or has_tanwin:
            count += 1
        i = j
    return max(1, count)


def estimate_baseline_count_duration(baseline_segments: list[Segment],
                                      baseline_texts: list[str] | None = None) -> float:
    """Fallback only -- see module docstring. Prefer estimate_tempo_ratio()
    whenever a reference recitation's own segments are available."""
    if not baseline_segments:
        return 0.15

    per_count_durations = []
    for i, seg in enumerate(baseline_segments):
        if seg.duration <= 0:
            continue
        harakah_count = 1
        if baseline_texts is not None and i < len(baseline_texts) and baseline_texts[i]:
            harakah_count = estimate_harakah_count(baseline_texts[i])
        per_count_durations.append(seg.duration / harakah_count)

    if not per_count_durations:
        return 0.15
    per_count_durations.sort()
    mid = len(per_count_durations) // 2
    if len(per_count_durations) % 2 == 1:
        return per_count_durations[mid]
    return (per_count_durations[mid - 1] + per_count_durations[mid]) / 2.0
