"""
build_specs.py

Offline batch job: builds real per-ayah tajweed specs by merging two
open datasets, then writes them to data/specs/{surah}_{ayah}.json.
This is the expensive step but only ever runs once per ayah (or
whenever you want to extend coverage to more surahs) — NOT per student
submission (that's assess_student.assess(), which just loads the
already-built spec).

Data sources (both CC BY 4.0 — credit the authors if you use this):
  1. Word-level timing for Al-Hussary's recitation:
     https://github.com/cpfair/quran-align/releases (release-2016-11-24)
     -> Husary_64kbps.json or Husary_Muallim_128kbps.json (teaching-paced)
  2. Tajweed rule locations:
     https://github.com/cpfair/quran-tajweed
     -> output/tajweed.hafs.uthmani-pause-sajdah.json
     (this repo is unmaintained; the maintainer suggests the Quran.com
     API as a current alternative for equivalent data if this ever
     disappears)
  3. Per-ayah Uthmani-script text, used only to locate word boundaries
     and to sanity-check rule offsets against expected trigger letters.
     This build used the `quran-json` npm package's data (itself
     Tanzil-derived) — NOT byte-identical to the specific 2017 Tanzil
     snapshot cpfair's annotations were built against, which is no
     longer fetchable from a public, unauthenticated URL. See "Known
     limitation" below for what that means in practice and how this
     script compensates.

Known limitation — annotation offset drift:
  cpfair/quran-tajweed's start/end character offsets were computed
  against one specific Tanzil.net snapshot. Any other Uthmani text
  source encodes diacritics slightly differently (e.g. sukun as U+0652
  vs U+06E1), which shifts character counts by a few positions in some
  ayahs. Rather than trust offsets blindly, this script:
    1. Extracts the text at each annotation's given offset.
    2. Checks it against a set of letters that rule is actually allowed
       to land on (e.g. madd -> ا/و/ي/dagger-alif; qalqalah -> ق ط ب ج د).
    3. If it doesn't match, searches +/- WINDOW characters for a nearby
       position that does, and uses that instead.
    4. If still no match, drops that one annotation rather than risk
       tagging the wrong word/rule.
  Measured against the FULL 6,236-ayah dataset: 63% of annotations
  matched directly, a further 34% were corrected by the local search,
  and 2.5% were dropped as unresolved. Within just the 14 surahs this
  app covers (373 ayahs): 94.7% resolved. This is good enough to be
  genuinely useful, but it is NOT the same guarantee as having the
  exact original text file — treat "unresolved" as "we don't actually
  know if the rule tag is right there, so we didn't add it" rather than
  silently getting it wrong.

Usage:
    python build_specs.py --align-json Husary_64kbps.json \\
        --tajweed-json tajweed.hafs.uthmani-pause-sajdah.json \\
        --quran-json quran.json \\
        --surahs 1,78,79,80,81,82,83,85,86,87,88,89,92,96 \\
        --out-dir data/specs

Omit --surahs to build specs for the entire Quran (all 6,236 ayahs).
"""

import argparse
import json
import unicodedata
from pathlib import Path


MADD_HARAKAT_COUNTS = {
    "madd_2": 2,
    "madd_246": 4,   # al-Aarid/al-Leen genuinely varies 2/4/6 by context;
                      # the source dataset doesn't disambiguate, so this
                      # defaults to 4 — see rules/madd.py's note on
                      # scoring this specific rule type more leniently.
    "madd_muttasil": 4,
    "madd_munfasil": 4,
    "madd_6": 6,
}

# Which base letters (diacritics stripped) each rule is allowed to land
# on — used to validate/correct annotation offsets against text-source
# drift. Rules not listed here (idghaam variants, ikhfa, iqlab, silent,
# etc.) aren't scored by rules/madd.py or rules/qalqalah.py yet, so
# their offsets are carried through unchecked; add entries here as you
# implement more rule checkers.
RULE_TRIGGER_LETTERS = {
    "madd_2": set("اوىي\u0670"),
    "madd_246": set("اوىي\u0670"),
    "madd_muttasil": set("اوىي\u0670"),
    "madd_munfasil": set("اوىي\u0670"),
    "madd_6": set("اوىي\u0670"),
    "qalqalah": set("قطبجد"),
    "hamzat_wasl": set("اٱ"),
    "lam_shamsiyyah": set("ل"),
    "ghunnah": set("نم"),
    "idghaam_shafawi": set("م"),
    "ikhfa_shafawi": set("م"),
}

_DIACRITIC_MARKS = set(
    "\u064B\u064C\u064D\u064E\u064F\u0650\u0651\u0652\u0653\u0654\u0655"
    "\u0656\u0657\u0658\u06E1\u06D6\u06D7\u06D8\u06D9\u06DA\u06DB\u06DC"
    "\u06DF\u06E0\u06E2\u06E3\u06E4\u06E5\u06E6\u06E7\u06E8\u06EA\u06EB"
    "\u06EC\u06ED"
)


def strip_diacritics(s: str) -> str:
    return "".join(c for c in s if c not in _DIACRITIC_MARKS)


def correct_annotation_offset(text: str, ann: dict, window: int = 6):
    """Returns (start, end, status) where status is one of
    'direct' | 'corrected' | 'unresolved' | 'unchecked'."""
    rule = ann["rule"]
    trig = RULE_TRIGGER_LETTERS.get(rule)
    start, end = ann["start"], ann["end"]
    span_len = max(1, end - start)

    if trig is None:
        return start, end, "unchecked"

    if 0 <= start <= len(text) and 0 <= end <= len(text):
        if any(c in trig for c in strip_diacritics(text[start:end])):
            return start, end, "direct"

    for shift in range(0, window + 1):
        for sign in ([0] if shift == 0 else [1, -1]):
            s2, e2 = start + sign * shift, start + sign * shift + span_len
            if s2 < 0 or e2 > len(text):
                continue
            if any(c in trig for c in strip_diacritics(text[s2:e2])):
                return s2, e2, "corrected"

    return start, end, "unresolved"


def build_word_char_spans(ayah_text: str):
    spans = []
    cursor = 0
    for i, word in enumerate(ayah_text.split(" ")):
        start = cursor
        end = start + len(word)
        spans.append({"word_index": i, "char_start": start, "char_end": end})
        cursor = end + 1
    return spans


def build_ayah_spec(word_timings: dict, corrected_annotations: list, word_spans: list) -> dict:
    spans_by_index = {s["word_index"]: s for s in word_spans}
    segments = []

    for word_start_idx, word_end_idx, start_ms, end_ms in word_timings["segments"]:
        matched = []
        for idx in range(word_start_idx, word_end_idx):
            span = spans_by_index.get(idx)
            if not span:
                continue
            for ann in corrected_annotations:
                if ann["start"] < span["char_end"] and ann["end"] > span["char_start"]:
                    matched.append(ann)

        label = f"word_{word_start_idx}_{word_end_idx}"
        rule_names = {a["rule"] for a in matched}

        # Deterministic priority when a word overlaps more than one madd
        # sub-rule (e.g. madd_6 AND madd_246 both tagging the same word):
        # picking via arbitrary set iteration is NOT reproducible across
        # runs (Python's hash randomization affects set order). Prefer
        # the most stringent/specific rule first.
        MADD_PRIORITY = ["madd_6", "madd_muttasil", "madd_munfasil", "madd_246", "madd_2"]
        if any(r.startswith("madd_") for r in rule_names):
            madd_rule = next((r for r in MADD_PRIORITY if r in rule_names),
                              next(r for r in rule_names if r.startswith("madd_")))
            segments.append({
                "label": label, "rule": "madd",
                "expected_counts": MADD_HARAKAT_COUNTS.get(madd_rule, 2),
                "start_ms": start_ms, "end_ms": end_ms,
            })
        elif "qalqalah" in rule_names:
            segments.append({"label": label, "rule": "qalqalah", "start_ms": start_ms, "end_ms": end_ms})
        else:
            segments.append({"label": label, "rule": "baseline", "start_ms": start_ms, "end_ms": end_ms})

    return {"surah": word_timings["surah"], "ayah": word_timings["ayah"], "segments": segments}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--align-json", required=True, help="e.g. Husary_64kbps.json from cpfair/quran-align")
    p.add_argument("--tajweed-json", required=True, help="tajweed.hafs.uthmani-pause-sajdah.json from cpfair/quran-tajweed")
    p.add_argument("--quran-json", required=True, help="per-surah Uthmani text, e.g. quran-json npm package's quran.json")
    p.add_argument("--surahs", default=None, help="comma-separated surah numbers, e.g. 1,78,79 (default: all 114)")
    p.add_argument("--out-dir", default="data/specs")
    p.add_argument("--window", type=int, default=6, help="max character shift to search when correcting offsets")
    args = p.parse_args()

    with open(args.align_json, encoding="utf-8") as f:
        word_timings_list = json.load(f)
    with open(args.tajweed_json, encoding="utf-8") as f:
        tajweed_list = json.load(f)
    with open(args.quran_json, encoding="utf-8") as f:
        quran = json.load(f)

    text_lookup = {}
    for ch in quran:
        for v in ch["verses"]:
            text_lookup[(ch["id"], v["id"])] = v["text"]

    tajweed_lookup = {(e["surah"], e["ayah"]): e for e in tajweed_list}
    timing_lookup = {(e["surah"], e["ayah"]): e for e in word_timings_list}

    wanted_surahs = None
    if args.surahs:
        wanted_surahs = {int(s) for s in args.surahs.split(",")}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = {"direct": 0, "corrected": 0, "unresolved": 0, "unchecked": 0}
    built = 0

    for (surah, ayah), timing in timing_lookup.items():
        if wanted_surahs is not None and surah not in wanted_surahs:
            continue
        text = text_lookup.get((surah, ayah))
        if text is None:
            continue

        tw = tajweed_lookup.get((surah, ayah))
        corrected_anns = []
        if tw:
            for ann in tw["annotations"]:
                s2, e2, status = correct_annotation_offset(text, ann, window=args.window)
                stats[status] += 1
                if status != "unresolved":
                    corrected_anns.append({"rule": ann["rule"], "start": s2, "end": e2})

        spans = build_word_char_spans(text)
        spec = build_ayah_spec(timing, corrected_anns, spans)

        with open(out_dir / f"{surah}_{ayah}.json", "w", encoding="utf-8") as f:
            json.dump(spec, f, ensure_ascii=False, indent=2)
        built += 1

    checkable = stats["direct"] + stats["corrected"] + stats["unresolved"]
    print(f"Built {built} ayah specs -> {out_dir}/")
    if checkable:
        print(f"Annotation resolution: direct={stats['direct']} corrected={stats['corrected']} "
              f"unresolved={stats['unresolved']} ({100*(stats['direct']+stats['corrected'])/checkable:.1f}% resolved)")
    print(f"(+{stats['unchecked']} annotations for rules with no trigger-letter checker defined yet, carried through as-is)")


if __name__ == "__main__":
    main()
