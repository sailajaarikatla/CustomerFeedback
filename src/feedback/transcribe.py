"""Convert call center recordings to text so they can join the rest of the feedback.

Requires faster-whisper (pip install faster-whisper). Writes a CSV in the same format as
the other feedback sources, so it can be passed to `pipeline.py run`.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}


def transcribe_folder(audio_dir: str | Path, hotel_id: str, out_csv: str | Path,
                      model_size: str = "small", team: str | None = "call_center") -> int:
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("Install faster-whisper to transcribe calls: pip install faster-whisper") from exc

    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    files = sorted(p for p in Path(audio_dir).iterdir() if p.suffix.lower() in AUDIO_EXTENSIONS)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["feedback_id", "source", "hotel_id", "team", "received_at", "text", "star_rating"])
        writer.writeheader()
        for f in files:
            segments, info = model.transcribe(str(f), vad_filter=True)   # language detected automatically (en / es)
            text = " ".join(s.text.strip() for s in segments)
            received = datetime.fromtimestamp(f.stat().st_mtime, tz=timezone.utc).isoformat()
            writer.writerow({"feedback_id": f"call-{f.stem}", "source": "call", "hotel_id": hotel_id, "team": team,
                             "received_at": received, "text": text, "star_rating": ""})
    return len(files)
