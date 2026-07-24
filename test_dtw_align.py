"""
test_dtw_align.py

Validates dtw_align by building a synthetic "reference" recitation (4
words) and a synthetic "student" recitation of the SAME words but with
DIFFERENT, NON-UNIFORM speed changes per word (word 2 much slower, word
3 faster, others unchanged) — the scenario where naive proportional
scaling would fail but DTW should still track each word correctly.

We know the true boundaries in both signals (since we generated them),
so we can measure DTW's error directly instead of just eyeballing it.
"""

import numpy as np
import soundfile as sf

from preprocessing import preprocess
from alignment import Segment, EnergySegmenter
from dtw_align import align_segments_to_target

SR = 16000


def tone(duration_sec, freq, amp=0.5):
    t = np.linspace(0, duration_sec, int(SR * duration_sec), endpoint=False)
    env = np.hanning(len(t))
    return amp * env * np.sin(2 * np.pi * freq * t)


def silence(duration_sec):
    return np.zeros(int(SR * duration_sec))


def build(word_durations, word_freqs, gap=0.2):
    audio_parts = []
    boundaries = []  # (start, end) per word, in seconds
    t = 0.0
    for i, (dur, freq) in enumerate(zip(word_durations, word_freqs)):
        audio_parts.append(tone(dur, freq))
        boundaries.append((t, t + dur))
        t += dur
        if i < len(word_durations) - 1:
            audio_parts.append(silence(gap))
            t += gap
    return np.concatenate(audio_parts), boundaries


if __name__ == "__main__":
    np.random.seed(1)

    word_freqs = [210, 195, 180, 220]

    # Reference ("Al-Hussary"): baseline durations
    ref_durations = [0.30, 0.40, 0.35, 0.30]
    ref_audio, ref_boundaries = build(ref_durations, word_freqs)
    sf.write("reference_husary.wav", ref_audio, SR)

    # Student: word 2 (index 1) is stretched 1.8x (rushed->correct or
    # over-long, doesn't matter for this test), word 3 (index 2) is
    # compressed to 0.6x — deliberately NON-uniform, unlike the earlier
    # demo where the whole recitation just ran at one constant tempo.
    student_durations = [0.30, ref_durations[1] * 1.8, ref_durations[2] * 0.6, 0.30]
    student_audio, student_true_boundaries = build(student_durations, word_freqs)
    sf.write("student_demo.wav", student_audio, SR)

    # Build reference Segments (as if these came from a quran-align
    # timing file for Husary)
    ref_segments = [
        Segment(start=s, end=e, label=f"word{i+1}")
        for i, (s, e) in enumerate(ref_boundaries)
    ]

    ref_y, ref_sr = preprocess("reference_husary.wav")
    student_y, student_sr = preprocess("student_demo.wav")

    predicted, match_quality = align_segments_to_target(ref_y, ref_sr, ref_segments, student_y, student_sr)
    print(f"match_quality (lower = more acoustically similar): {match_quality:.4f}\n")

    print(f"{'word':<8}{'true_start':>12}{'pred_start':>12}{'err_ms':>10}   {'true_end':>10}{'pred_end':>10}{'err_ms':>10}")
    for i, (seg, (true_s, true_e)) in enumerate(zip(predicted, student_true_boundaries)):
        err_start_ms = abs(seg.start - true_s) * 1000
        err_end_ms = abs(seg.end - true_e) * 1000
        print(f"word{i+1:<4}{true_s:>12.3f}{seg.start:>12.3f}{err_start_ms:>10.1f}   {true_e:>10.3f}{seg.end:>10.3f}{err_end_ms:>10.1f}")
