"""
main.py

FastAPI microservice implementing the architecture recommended in the
prototype's own README: a small internal service your existing app
calls with (surah, ayah, student_audio) and gets back a full tajweed
report — keeping librosa/numpy/scipy audio-processing dependencies
isolated from your main app instead of embedding them in it.

    POST /assess
      form fields: surah (int), ayah (int)
      file field:  audio (the student's recording, any format ffmpeg
                    can decode: webm, mp4/m4a, wav, mp3, ogg, ...)
      -> JSON: { report: {...}, timing_vs_husary: [...] }

    GET /ayahs
      -> list of {surah, ayah} pairs this instance has a real spec for

    GET /health
      -> {"status": "ok"}

Reference audio (Al-Hussary, from everyayah.com) and per-ayah specs
(built offline — see build_specs.py) are cached in data/audio_cache/
and data/specs/ respectively. On a cache miss for reference audio, this
downloads it on first request and caches it for all future requests —
the expensive part (spec generation) is NOT done here; it's a batch
job that already ran (see data/specs/*.json and build_specs.py).
"""

import json
import os
import tempfile
from pathlib import Path

from starlette.concurrency import run_in_threadpool
import httpx
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from assess_student import assess

BASE_DIR = Path(__file__).parent
SPECS_DIR = BASE_DIR / "data" / "specs"
AUDIO_CACHE_DIR = BASE_DIR / "data" / "audio_cache"
AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# everyayah.com filenames are <surah 3-digit><ayah 3-digit>.mp3
HUSARY_URL_TEMPLATE = "https://everyayah.com/data/Husary_128kbps/{surah:03d}{ayah:03d}.mp3"

app = FastAPI(title="Tajweed Recitation Assessment Service", version="0.1.0")

# Loosen for local/dev use; tighten allow_origins to your actual app's
# domain before deploying publicly.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def spec_path_for(surah: int, ayah: int) -> Path:
    return SPECS_DIR / f"{surah}_{ayah}.json"


def reference_audio_path_for(surah: int, ayah: int) -> Path:
    return AUDIO_CACHE_DIR / f"{surah}_{ayah}.mp3"


async def ensure_reference_audio(surah: int, ayah: int) -> Path:
    path = reference_audio_path_for(surah, ayah)
    if path.exists():
        return path

    url = HUSARY_URL_TEMPLATE.format(surah=surah, ayah=ayah)
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(url)
        if resp.status_code != 200:
            raise HTTPException(
                status_code=502,
                detail=f"Could not download Al-Hussary reference audio from {url} "
                       f"(status {resp.status_code}). Check everyayah.com is reachable "
                       f"and confirm their usage terms permit this before deploying.",
            )
        path.write_bytes(resp.content)
    return path


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ayahs")
def list_available_ayahs():
    pairs = []
    for f in sorted(SPECS_DIR.glob("*.json")):
        surah_str, ayah_str = f.stem.split("_")
        pairs.append({"surah": int(surah_str), "ayah": int(ayah_str)})
    return {"count": len(pairs), "ayahs": pairs}


@app.post("/assess")
async def assess_endpoint(
    surah: int = Form(...),
    ayah: int = Form(...),
    audio: UploadFile = File(...),
):
    spec_path = spec_path_for(surah, ayah)
    if not spec_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"No tajweed spec built for surah {surah}, ayah {ayah} yet. "
                   f"See GET /ayahs for what's currently available, or run "
                   f"build_specs.py to add more.",
        )

    try:
        reference_audio_path = await ensure_reference_audio(surah, ayah)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Reference audio fetch failed: {e}")

    # Student audio arrives as an upload (often webm/opus from
    # MediaRecorder in the browser) — write to a temp file so
    # librosa/ffmpeg can decode it regardless of format.
    suffix = Path(audio.filename or "student.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await audio.read())
        student_path = tmp.name
    from starlette.concurrency import run_in_threadpool
    try:
        result = await run_in_threadpool(assess, str(reference_audio_path), str(spec_path), student_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Assessment failed: {e}")
    finally:
        try:
            os.unlink(student_path)
        except OSError:
            pass

    return result


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
