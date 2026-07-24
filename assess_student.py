"""
assess_student.py

The integration-ready version of compare.py: instead of comparing two
arbitrary recitations against a hand-written spec, this assesses ONE
student recitation against a REFERENCE profile built from Al-Hussary
(see reference_builder.py) for a specific ayah.

    python assess_student.py husary_001004.wav husary_001004_spec.json student.wav

Where husary_*_spec.json is a per-ayah spec produced by
reference_builder.build_ayah_spec() (segments carry start_ms/end_ms —
Al-Hussary's OWN timing, taken directly from the quran-align data,
not re-detected).

Flow:
  1. Preprocess both the reference (Al-Hussary) and student audio.
  2. Build reference Segments from the spec's start_ms/end_ms.
  3. DTW-align those segments onto the student's recording (dtw_align.py)
     — this replaces EnergySegmenter entirely; no guessing where words
     are in the student's audio.
  4. Calibrate "1 count" from the student's own baseline segments.
  5. Run the same rule checks as before (madd, qalqalah) on the
     DTW-mapped segments.
  6. Report the student's score, plus how their per-word timing compares
     directly to Al-Hussary's own (since we know his timing too).
"""

import argparse
import json
import sys

from preprocessing import preprocess
from alignment import Segment
from dtw_align import align_segments_to_target
from rules.madd import estimate_tempo_ratio, check_madd
from rules.qalqalah import check_qalqalah
from scoring import RuleScore, RecitationReport


def load_reference_segments(spec: dict) -> list[Segment]:
    segments = []
    for s in spec["segments"]:
        segments.append(Segment(
            start=s["start_ms"] / 1000.0,
            end=s["end_ms"] / 1000.0,
            label=s["label"],
        ))
    return segments


def assess(reference_audio_path: str, spec_path: str, student_audio_path: str) -> dict:
    with open(spec_path) as f:
        spec = json.load(f)

    ref_y, ref_sr = preprocess(reference_audio_path)
    student_y, student_sr = preprocess(student_audio_path)

    ref_segments = load_reference_segments(spec)
    student_segments = align_segments_to_target(ref_y, ref_sr, ref_segments, student_y, student_sr)

    # Re-attach spec metadata (rule type, expected_counts) by position —
    # safe here because DTW preserves the ORDER of segments; it only
    # remaps their timing, so this isn't the fragile order-matching from
    # compare.py (there, ORDER also had to imply IDENTITY across two
    # independently-segmented recordings).
    spec_segments = spec["segments"]

    # Tempo calibration: compare the student's OWN baseline (non-madd)
    # pacing directly against Al-Hussary's baseline pacing for the same
    # words, in this same ayah. See rules/madd.py's module docstring for
    # why this (rather than trying to derive an abstract "seconds per
    # count") is the right way to calibrate elongation duration.
    student_baseline_segments = [
        seg for seg, sp in zip(student_segments, spec_segments) if sp["rule"] == "baseline"
    ]
    husary_baseline_segments = [
        ref_seg for ref_seg, sp in zip(ref_segments, spec_segments) if sp["rule"] == "baseline"
    ]
    tempo_ratio = estimate_tempo_ratio(student_baseline_segments, husary_baseline_segments)

    rule_scores = []
    husary_timing_comparison = []

    for seg, sp, ref_seg in zip(student_segments, spec_segments, ref_segments):
        rule = sp["rule"]
        husary_timing_comparison.append({
            "label": seg.label,
            "husary_duration_sec": round(ref_seg.duration, 3),
            "student_duration_sec": round(seg.duration, 3),
        })

        if rule == "baseline":
            rule_scores.append(RuleScore("baseline", seg.label, 100.0, "reference", {}))

        elif rule == "madd":
            result = check_madd(
                seg, expected_counts=sp["expected_counts"],
                reference_segment=ref_seg, tempo_ratio=tempo_ratio,
            )
            rule_scores.append(RuleScore(
                "madd", seg.label, result.score, result.verdict,
                {"expected_counts": result.expected_counts, "measured_counts": result.measured_counts,
                 "husary_duration_sec": round(ref_seg.duration, 3), "tempo_ratio": round(tempo_ratio, 3)},
            ))

        elif rule == "qalqalah":
            start_sample = int(seg.start * student_sr)
            end_sample = int(seg.end * student_sr)
            result = check_qalqalah(student_y[start_sample:end_sample], student_sr, label=seg.label)
            rule_scores.append(RuleScore(
                "qalqalah", seg.label, result.confidence, result.verdict, {"detected": result.detected},
            ))

    report = RecitationReport(name="Student", rule_scores=rule_scores)

    return {
        "report": report.to_dict(),
        "timing_vs_husary": husary_timing_comparison,
    }


def main():
    parser = argparse.ArgumentParser(description="Assess a student recitation against an Al-Hussary reference.")
    parser.add_argument("reference_audio", help="Path to Al-Hussary's reference audio for this ayah")
    parser.add_argument("spec", help="Path to the per-ayah spec (from reference_builder.py)")
    parser.add_argument("student_audio", help="Path to the student's recitation of the same ayah")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    result = assess(args.reference_audio, args.spec, args.student_audio)
    print(json.dumps(result, indent=2, ensure_ascii=False))

    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\nSaved to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
