"""Transcription worker. Runs inside the faster-whisper venv, never in the front-end venv.

Protocol (JSON lines): the first stdout line is {"ready": true, "device": ..., "model": ...}
once the model is loaded. Then each stdin line is {"audio": PATH, "language": LANG|null}
and gets one stdout line {"words": [[word, start, end], ...], "language": ..., "audio_s": ...,
"secs": ...} or {"error": "..."}. EOF on stdin ends the worker.

Stdlib plus faster_whisper only: this file is executed by path with the worker venv's python.
"""
from __future__ import annotations

import argparse
import json
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", choices=["cuda", "cpu"], required=True)
    ap.add_argument("--compute-type", default=None)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()

    from faster_whisper import WhisperModel

    ct = a.compute_type or ("int8_float16" if a.device == "cuda" else "int8")
    t = time.time()
    model = WhisperModel(a.model, device=a.device, compute_type=ct, cpu_threads=a.threads)
    print(json.dumps({"ready": True, "device": a.device, "model": a.model, "compute_type": ct,
                      "load_s": round(time.time() - t, 2)}), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            t = time.time()
            segs, info = model.transcribe(
                req["audio"], language=req.get("language"), beam_size=req.get("beam", 1),
                word_timestamps=True, vad_filter=True, condition_on_previous_text=False,
            )
            words = []
            for s in segs:
                for w in s.words or []:
                    words.append([w.word.strip(), round(w.start, 2), round(w.end, 2)])
            out = {"words": words, "language": info.language, "audio_s": round(info.duration, 1),
                   "secs": round(time.time() - t, 2)}
        except Exception as exc:  # report per file; the worker stays up for the next one
            out = {"error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(out, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
