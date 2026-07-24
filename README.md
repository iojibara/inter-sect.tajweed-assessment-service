# Tajweed Recitation Assessment Microservice

A small FastAPI service that assesses a student's recitation of a
specific ayah against Sheikh Al-Hussary's reference recitation, scored
per tajweed rule (currently: **madd** elongation and **qalqalah**
bounce). This is the backend microservice recommended in the original
prototype's own README — designed to be called from your existing app
(the Juzz 30 Learning System, Base44, or anything else) rather than
embedded directly in it.

## What's real here (and what isn't yet)

This started as a prototype with only 2 files that actually ran and
several referenced-but-missing modules. Since then:

- **`preprocessing.py`, `alignment.py`, `rules/madd.py`,
  `rules/qalqalah.py`, `scoring.py`** — written from scratch to match
  the interfaces `assess_student.py` already expected. Tested end-to-end
  with synthetic audio (see "Testing" below).
- **`dtw_align.py`** — unchanged from the prototype; was already real
  and tested.
- **`data/specs/*.json` (373 files)** — these are **real**, not mock
  data. Built by merging:
  - Actual Al-Hussary word-timing data from
    [cpfair/quran-align](https://github.com/cpfair/quran-align)
    (CC BY 4.0)
  - Actual tajweed rule locations from
    [cpfair/quran-tajweed](https://github.com/cpfair/quran-tajweed)
    (CC BY 4.0; repo is unmaintained — see their README for the
    Quran.com API as a current alternative if this data ever
    disappears)
  - Per-ayah Uthmani text from the `quran-json` npm package, used to
    locate word boundaries and validate rule-annotation offsets
  - See **"Known limitation: annotation offset drift"** below —
    94.7% of tajweed annotations in these 14 surahs resolved cleanly;
    the rest were dropped rather than risk mistagging a rule.
- **Ghunnah, idghaam, ikhfa, tafkheem/tarqeeq detectors** — **not
  implemented.** Words tagged with these rules are currently scored as
  `"baseline"` (i.e. timing-only, no rule-specific check). Extending
  `rules/` with real detectors for these is the next big piece of work
  — see "Extending this" below.
- **Threshold calibration** (qalqalah's dip/bounce ratios, madd's
  tolerance band) — tuned by hand against synthetic audio, same as the
  original prototype. **Not validated against real recordings** with
  known-correct/known-incorrect labels. Treat scores as a reasonable
  first pass, not a certified grade, until you've calibrated against
  real labeled examples.

## Known limitation: annotation offset drift

`cpfair/quran-tajweed`'s character offsets were computed against one
specific 2017 Tanzil.net snapshot that's no longer fetchable from a
public, unauthenticated URL. Any other Uthmani text source encodes
diacritics slightly differently, shifting character counts by a few
positions for some ayahs.

`build_specs.py` compensates by checking each rule annotation lands on
a letter that rule is actually allowed to trigger on (e.g. madd only on
ا/و/ي), and searching a small window (±6 characters) for a nearby
correct position if the given offset misses. Annotations that still
don't resolve are **dropped**, not guessed at.

Measured results:
- **Whole Quran** (6,236 ayahs, sanity-checked before committing to
  this approach): 63% direct match, 34% corrected, 2.5% dropped.
- **This app's 14 surahs** (373 ayahs, what's actually shipped in
  `data/specs/`): 94.7% resolved.

If you can get the exact original Tanzil snapshot cpfair used (linked
in their README), re-running `build_specs.py` with it as `--quran-json`
input would eliminate this gap entirely.

## API

### `POST /assess`
```
curl -X POST http://localhost:8000/assess \
  -F "surah=1" -F "ayah=1" \
  -F "audio=@student_recording.webm"
```
Returns:
```json
{
  "report": {
    "name": "Student",
    "overall_score": 86.8,
    "by_rule_type": {"baseline": 100.0, "madd": 73.7},
    "segments": [ {"rule_type": "...", "segment_label": "...", "score": ..., "verdict": "...", "details": {...}}, ... ]
  },
  "timing_vs_husary": [ {"label": "...", "husary_duration_sec": ..., "student_duration_sec": ...}, ... ]
}
```
Accepts any audio format `ffmpeg` can decode (webm/opus straight from
a browser's `MediaRecorder`, m4a, wav, mp3, ...).

### `GET /ayahs`
Lists which `{surah, ayah}` pairs have a real spec built and are
therefore assessable right now.

### `GET /health`
Basic liveness check.

## Running locally

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

## Deploying

Needs a real container (Render, Fly.io, Google Cloud Run, a small VPS
— not pure serverless like a bare AWS Lambda), because `librosa` and
`soundfile` depend on `ffmpeg`/`libsndfile` as system libraries, not
just Python packages.

```bash
docker build -t tajweed-assess .
docker run -p 8000:8000 tajweed-assess
```

Before deploying publicly: check
[everyayah.com](https://everyayah.com)'s usage terms for bundling/
proxying Al-Hussary's audio in a product, and give attribution for the
CC BY 4.0 datasets above if you extend or redistribute the specs.

## Extending this

- **Add more surahs/ayahs**: run `build_specs.py` with a wider
  `--surahs` list (or omit it for all 114 surahs) — the datasets
  already cover the whole Quran, only 14 surahs' worth of specs are
  currently generated.
- **Add ghunnah/idghaam/ikhfa/tafkheem checkers**: create
  `rules/ghunnah.py` etc. following the same pattern as
  `rules/qalqalah.py` (a `check_X(segment_audio, sr, label)` function
  returning a small result dataclass), wire it into `assess_student.py`'s
  rule dispatch, and add the rule's trigger letters to
  `RULE_TRIGGER_LETTERS` in `build_specs.py` so offset-correction covers
  it too. `praat-parselmouth` (formant/pitch extraction) is the natural
  tool for these — nasal resonance (ghunnah) and merge quality
  (idghaam/ikhfa) are primarily about formant shifts.
- **Real threshold calibration**: collect a small labeled dataset (a
  few reciters, known-correct vs. known-incorrect per rule) and tune
  `dip_threshold_ratio`/`bounce_threshold_ratio` in
  `rules/qalqalah.py` and `tolerance_ratio` in `rules/madd.py` against
  it, instead of the current hand-picked defaults.
- **Swap `EnergySegmenter` for real forced alignment**: only matters if
  you use `EnergySegmenter` directly (e.g. to segment audio you don't
  have reference timing for) — `assess_student.py`'s main path uses
  `dtw_align.py` instead, anchored to Al-Hussary's known timing, which
  sidesteps this limitation already.

## Testing

```bash
python test_dtw_align.py     # validates DTW alignment against synthetic audio with non-uniform tempo
```
There's no automated test suite for the rule checkers yet — they were
validated manually against synthetic dip/bounce and duration-scaled
signals during development (see the module docstrings in
`rules/madd.py` / `rules/qalqalah.py` for what "correct" looks like).
Building a proper pytest suite around known synthetic cases would be a
good next addition.
