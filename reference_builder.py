"""
reference_builder.py

Merges two independent open datasets into ONE per-ayah reference spec
that the rest of this pipeline can consume directly:

  1. Word-level timing data for Al-Hussary's recitation, from
     https://github.com/cpfair/quran-align (CC BY 4.0)
     Format per ayah: {"surah":, "ayah":, "segments": [[word_start_index,
     word_end_index, start_msec, end_msec], ...]}

  2. Tajweed rule locations, from
     https://github.com/cpfair/quran-tajweed (CC BY 4.0)
     Format per ayah: {"surah":, "ayah":, "annotations": [{"rule":,
     "start":, "end":}, ...]} — start/end are Unicode codepoint offsets
     into the Tanzil.net Uthmani Qur'an text file (the WHOLE file, not
     just this ayah).

Output: one spec per ayah, in the SAME format compare.py/assess_student.py
already consume (segments with a label + rule type + rule parameters),
except now it's machine-generated for all 6,236 ayahs instead of hand-typed.

IMPORTANT — this file demonstrates the MERGE LOGIC with realistic mock
inputs matching the documented schemas above; it is not run against the
real datasets in this sandbox (fetching them hit a GitHub API rate
limit here). To use for real:

  1. Download the quran-align release timing file for Husary_Muallim_128kbps
     or Husary_64kbps from https://github.com/cpfair/quran-align/releases
  2. Download output/tajweed.hafs.uthmani-pause-sajdah.json from
     https://github.com/cpfair/quran-tajweed
     and the matching quran-uthmani.txt text file linked in that repo's README
  3. Point WORD_TIMINGS_PATH / TAJWEED_ANNOTATIONS_PATH / UTHMANI_TEXT_PATH
     below at your local copies and run build_all_specs().
"""

import json
from dataclasses import dataclass


MADD_HARAKAT_COUNTS = {
    "madd_2": 2,
    "madd_246": 4,       # al-Aarid/al-Leen varies 2/4/6; 4 is a reasonable
                          # default — see note in check_madd's tolerance band
    "madd_muttasil": 4,
    "madd_munfasil": 4,
    "madd_6": 6,
}


@dataclass
class WordCharSpan:
    word_index: int
    char_start: int  # offset into the FULL Tanzil Uthmani text file
    char_end: int


def build_word_char_spans(uthmani_text: str, ayah_char_offset: int) -> list[WordCharSpan]:
    """
    Given the raw text of ONE ayah and where that ayah starts within the
    full Tanzil text file, returns the (global) character span of each
    space-separated word — matching how quran-align defines "word" and
    how quran-tajweed's character offsets are indexed.
    """
    spans = []
    cursor = ayah_char_offset
    for i, word in enumerate(uthmani_text.split(" ")):
        start = cursor
        end = start + len(word)
        spans.append(WordCharSpan(word_index=i, char_start=start, char_end=end))
        cursor = end + 1  # +1 for the space
    return spans


def rule_for_word(word_span: WordCharSpan, annotations: list[dict]) -> list[dict]:
    """Returns all tajweed annotations whose char range overlaps this word."""
    matches = []
    for ann in annotations:
        if ann["start"] < word_span.char_end and ann["end"] > word_span.char_start:
            matches.append(ann)
    return matches


def build_ayah_spec(word_timings: dict, tajweed_data: dict, word_char_spans: list[WordCharSpan]) -> dict:
    """
    word_timings: one entry from a quran-align JSON file, e.g.
        {"surah": 1, "ayah": 1, "segments": [[0, 1, 0, 850], [1, 2, 850, 1400], ...]}
    tajweed_data: one entry from quran-tajweed's JSON file, e.g.
        {"surah": 1, "ayah": 1, "annotations": [{"rule": "madd_6", "start": 245, "end": 247}]}
    word_char_spans: from build_word_char_spans(), one per word in this ayah

    Returns a spec dict in the same shape compare.py/assess_student.py expect.
    """
    spans_by_index = {s.word_index: s for s in word_char_spans}
    segments = []

    for word_start_idx, word_end_idx, start_ms, end_ms in word_timings["segments"]:
        # A "segment" can span multiple words (quran-align sometimes
        # merges words it couldn't confidently split) — treat the whole
        # span as one unit, checking for rules across all its words.
        matched_rules = []
        for idx in range(word_start_idx, word_end_idx):
            span = spans_by_index.get(idx)
            if span:
                matched_rules.extend(rule_for_word(span, tajweed_data["annotations"]))

        label = f"word_{word_start_idx}_{word_end_idx}"

        # Prefer the most specific/pedagogically relevant rule if several
        # tags overlap this segment; extend this list as more rule
        # checkers (rules/ghunnah.py etc.) are implemented.
        rule_names = {r["rule"] for r in matched_rules}
        # Deterministic priority when a word overlaps more than one madd
        # sub-rule — arbitrary set iteration is NOT reproducible across
        # runs due to Python's hash randomization. See build_specs.py
        # (the actively-used spec builder) for the same fix.
        MADD_PRIORITY = ["madd_6", "madd_muttasil", "madd_munfasil", "madd_246", "madd_2"]
        if any(r.startswith("madd_") for r in rule_names):
            madd_rule = next((r for r in MADD_PRIORITY if r in rule_names),
                              next(r for r in rule_names if r.startswith("madd_")))
            segments.append({
                "label": label,
                "rule": "madd",
                "expected_counts": MADD_HARAKAT_COUNTS.get(madd_rule, 2),
                "start_ms": start_ms,
                "end_ms": end_ms,
            })
        elif "qalqalah" in rule_names:
            segments.append({
                "label": label, "rule": "qalqalah",
                "start_ms": start_ms, "end_ms": end_ms,
            })
        else:
            segments.append({
                "label": label, "rule": "baseline",
                "start_ms": start_ms, "end_ms": end_ms,
            })

    return {
        "surah": word_timings["surah"],
        "ayah": word_timings["ayah"],
        "segments": segments,
    }


# ---------------------------------------------------------------------------
# Demonstration with realistic MOCK data matching the real schemas above.
# Replace with real files (see module docstring) to generate real specs.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Mock Al-Fatiha ayah 4 text ("Maaliki yawmid-Deen") purely to exercise
    # the merge logic end-to-end; NOT fetched from the real corpus.
    mock_ayah_text = "مَالِكِ يَوْمِ الدِّينِ"
    mock_ayah_char_offset = 0  # pretend this ayah starts at file offset 0

    word_spans = build_word_char_spans(mock_ayah_text, mock_ayah_char_offset)

    mock_word_timings = {
        "surah": 1, "ayah": 4,
        "segments": [[0, 1, 0, 650], [1, 2, 650, 1100], [2, 3, 1100, 1900]],
    }
    mock_tajweed = {
        "surah": 1, "ayah": 4,
        "annotations": [
            # pretend "يَوْمِ" (word index 1) contains a 2-harakat madd
            {"rule": "madd_2", "start": word_spans[1].char_start, "end": word_spans[1].char_end},
        ],
    }

    spec = build_ayah_spec(mock_word_timings, mock_tajweed, word_spans)
    print(json.dumps(spec, indent=2, ensure_ascii=False))
