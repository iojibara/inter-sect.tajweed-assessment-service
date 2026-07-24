"""
rules/madd.py

Checks whether an elongated vowel (madd) was held for the expected
number of "counts" (harakat). A count isn't an absolute duration — it's
calibrated to THIS reciter's own tempo, using their baseline (non-madd)
segments as the "1 count" reference. That's the right idea (tempo
varies hugely between a slow teaching-paced reciter and a fast one),
but it assumes the baseline segments themselves are well-formed —
garbage in, garbage out (see README limitations).
"""

from dataclasses import dataclass

from alignment import Segment


@dataclass
class MaddResult:
    verdict: str        # "correct" | "too_short" | "too_long"
    score: float         # 0-100
    expected_counts: float
    measured_counts: float


def estimate_baseline_count_duration(baseline_segments: list[Segment]) -> float:
    """
    baseline_segments: Segments tagged "baseline" in the spec (i.e. NOT
        subject to any elongation rule) — used as this reciter's own
        reference for what "1 count" (harakah) sounds like.

    Returns the estimated duration (seconds) of one count, taken as the
    median baseline segment duration. Median (not mean) so one unusually
    long/short baseline segment doesn't skew the whole calibration.
    """
    if not baseline_segments:
        return 0.15  # ~150ms is a reasonable generic fallback

    durations = sorted(seg.duration for seg in baseline_segments if seg.duration > 0)
    if not durations:
        return 0.15
    mid = len(durations) // 2
    if len(durations) % 2 == 1:
        return durations[mid]
    return (durations[mid - 1] + durations[mid]) / 2.0


def check_madd(segment: Segment, expected_counts: float,
               baseline_count_duration: float,
               tolerance_ratio: float = 0.35) -> MaddResult:
    """
    segment: the (DTW-mapped, i.e. already in the student's own
        timeline) madd segment to check.
    expected_counts: from the spec (2, 4, 5, or 6 harakat depending on
        madd type — see reference_builder.MADD_HARAKAT_COUNTS).
    baseline_count_duration: seconds per count, from
        estimate_baseline_count_duration() on THIS SAME recording.
    tolerance_ratio: how far off (as a fraction of expected_counts)
        counts as "close enough" to score 100. Wider than you might
        expect on purpose — natural speech doesn't hit exact multiples,
        and DTW/segmentation timing has its own slop.

    Note on madd_246 (al-Aarid/al-Leen): this rule genuinely allows
    2, 4, OR 6 harakat depending on context the tajweed dataset doesn't
    disambiguate (reference_builder.py defaults to 4). If you're seeing
    lots of "too_short"/"too_long" verdicts specifically on this rule
    type, that's the likely reason — consider scoring it more leniently
    or extending reference_builder's merge logic with a secondary source
    before trusting it as strictly as the fixed-count rules (madd_2,
    madd_6).
    """
    if baseline_count_duration <= 0:
        baseline_count_duration = 0.15

    measured_counts = segment.duration / baseline_count_duration
    deviation = abs(measured_counts - expected_counts) / max(expected_counts, 1e-6)

    # Smooth exponential falloff: right at tolerance_ratio deviation ~63,
    # decaying gracefully rather than a flat plateau, so "somewhat off"
    # and "very off" recitations are visibly distinguishable.
    import math
    score = 100.0 * math.exp(-1.0 * (deviation / tolerance_ratio))

    if measured_counts < expected_counts * (1 - tolerance_ratio):
        verdict = "too_short"
    elif measured_counts > expected_counts * (1 + tolerance_ratio):
        verdict = "too_long"
    else:
        verdict = "correct"

    return MaddResult(
        verdict=verdict,
        score=round(score, 1),
        expected_counts=expected_counts,
        measured_counts=round(measured_counts, 2),
    )
