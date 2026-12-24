"""Build a dataset from a cloned voice instead of recordings.

A speech server that already has the clone reads a sentence list; the clips
land straight in dataset/wavs with their exact text in metadata.csv, so
prepare and transcribe have nothing left to do.

The server speaks the ElevenLabs API (GET /v1/voices, POST
/v1/text-to-speech/{voice_id}). VOICE_CLONE_URL is whatever precedes /v1;
for a server that serves this API below a prefix (VoiceStudio:
http://host:3900/elevenlabs) the prefix is found automatically.

Cloned voices sometimes drop words or append leftovers of their reference
clip. `check` transcribes every clip on the GPU and moves mismatches to
dataset/quarantine, where the usual restore works.
"""
from __future__ import annotations

import csv
import difflib
import hashlib
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
import wave
from collections.abc import Callable
from pathlib import Path

from . import clean as clean_mod
from . import metadata
from .config import TIERS, Project
from .validate import BAD_TEXT

SENTENCES_DIR = Path(__file__).parent / "sentences"
SEED = 602935868          # constant: the same delivery across the dataset
MATCH_THRESHOLD = 0.8     # word similarity below this is a garbled clip
SAVE_EVERY = 25           # clips between metadata writes
RETRIES, RETRY_WAIT = 20, 15.0   # rides out a server restart (5 min)
TRIM_PAD = 0.1            # seconds of silence kept at either end
MAX_CHARS = 250


class ServerError(RuntimeError):
    """The speech server is missing, refuses us, or stopped answering."""


# ---------------------------------------------------------------- the server

class Server:
    def __init__(self, url: str, key: str | None = None):
        self.url = url.rstrip("/").removesuffix("/v1")
        self.key = key
        self._prefix: str | None = None

    @classmethod
    def from_env(cls) -> "Server | None":
        url = os.environ.get("VOICE_CLONE_URL", "").strip()
        if not url:
            return None
        return cls(url, os.environ.get("VOICE_CLONE_KEY", "").strip() or None)

    def _open(self, path: str, body: dict | None = None, timeout: float = 300):
        headers = {"User-Agent": "piper-trainer"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
            headers["xi-api-key"] = self.key
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        return urllib.request.urlopen(
            urllib.request.Request(self.url + path, data=data,
                                   headers=headers), timeout=timeout)

    def voices(self) -> list[dict]:
        """[{id, name, category}], cloned voices first."""
        err: Exception | None = None
        for prefix in ("", "/elevenlabs"):
            try:
                with self._open(f"{prefix}/v1/voices", timeout=15) as r:
                    listed = json.load(r)["voices"]
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403):
                    raise ServerError(
                        f"the voice server refused the API key "
                        f"(HTTP {exc.code})") from exc
                err = exc
                continue
            except (KeyError, TypeError, ValueError) as exc:
                err = exc       # answered, but not with this API
                continue
            except OSError as exc:
                raise ServerError(
                    f"the voice server at {self.url} does not answer "
                    f"({getattr(exc, 'reason', exc)})") from exc
            self._prefix = prefix
            out = [{"id": v["voice_id"], "name": v.get("name") or v["voice_id"],
                    "category": v.get("category")} for v in listed]
            return sorted(out, key=lambda v: (v["category"] != "cloned",
                                              v["name"].lower()))
        raise ServerError(f"no ElevenLabs-compatible API at {self.url} ({err})")

    def speak(self, voice_id: str, text: str, rate: int,
              language: str | None = None) -> bytes:
        if self._prefix is None:
            self.voices()
        body: dict = {"text": text, "seed": SEED}
        if language:
            body["language_code"] = language
        path = (f"{self._prefix}/v1/text-to-speech/{voice_id}"
                f"?output_format=wav_{rate}")
        for attempt in range(1, RETRIES + 1):
            try:
                with self._open(path, body) as r:
                    return r.read()
            except urllib.error.HTTPError as exc:
                if exc.code < 500 and exc.code != 429:
                    detail = exc.read(300).decode("utf-8", "replace")
                    raise ServerError(f"the voice server rejected the "
                                      f"request (HTTP {exc.code}): "
                                      f"{detail}") from exc
                reason: object = f"HTTP {exc.code}"
            except OSError as exc:
                reason = getattr(exc, "reason", exc)
            if attempt < RETRIES:
                print(f"voice server not available ({reason}); trying again "
                      f"in {RETRY_WAIT:.0f} s", flush=True)
                time.sleep(RETRY_WAIT)
        raise ServerError(f"the voice server stopped answering ({reason}). "
                          f"Finished clips are kept; run this again to "
                          f"continue.")


# ----------------------------------------------------------------- sentences

def sentence_lists() -> dict[str, int]:
    """Bundled lists: language family -> number of sentences."""
    return {p.stem: len(p.read_text(encoding="utf-8").splitlines())
            for p in sorted(SENTENCES_DIR.glob("*.txt"))}


def usable_sentences(text: str) -> tuple[list[str], int]:
    """(sentences, skipped). Digits and abbreviations are skipped because
    training refuses them, and because nobody can say how
    the server read them, and a wrong transcript is worse than none."""
    out: list[str] = []
    seen: set[str] = set()
    skipped = 0
    for line in text.splitlines():
        line = " ".join(line.split())
        if not line or line in seen:
            continue
        seen.add(line)
        if (re.search(r"\d", line) or BAD_TEXT.search(line)
                or len(line) > MAX_CHARS
                or not re.search(r"[^\W\d_]{2}", line)):
            skipped += 1
            continue
        out.append(line)
    return out, skipped


def bundled_sentences(family: str) -> str:
    path = SENTENCES_DIR / f"{family}.txt"
    if family not in sentence_lists():
        raise RuntimeError(
            f"there is no built-in sentence list for {family!r}; paste your "
            f"own sentences, one per line")
    return path.read_text(encoding="utf-8")


def clip_id(text: str) -> str:
    """Derived from the text, so an edited list never pairs a clip with the
    wrong sentence and a repeated run finds what it already has."""
    return "clone_" + hashlib.sha1(text.encode()).hexdigest()[:12]


# --------------------------------------------------------------------- audio

def write_clip(data: bytes, dest: Path, rate: int) -> float:
    """Any audio -> trimmed mono 16-bit WAV; returns its duration."""
    pcm = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", "pipe:0", "-ac", "1",
         "-ar", str(rate), "-f", "s16le", "pipe:1"],
        input=data, capture_output=True, check=True).stdout
    pcm = trim_silence(pcm, rate)
    tmp = dest.with_suffix(".part")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    tmp.replace(dest)      # a killed job never leaves half a clip behind
    return len(pcm) / 2 / rate


def trim_silence(pcm: bytes, rate: int, floor: float = 0.01) -> bytes:
    """Cut leading and trailing silence to TRIM_PAD (floor: share of peak)."""
    import numpy as np

    a = np.frombuffer(pcm, dtype=np.int16)
    if not a.size:
        return pcm
    level = np.abs(a.astype(np.int32))
    loud = np.flatnonzero(level > max(1, int(level.max() * floor)))
    if not loud.size:
        return pcm
    pad = int(TRIM_PAD * rate)
    return a[max(0, loud[0] - pad):loud[-1] + pad + 1].tobytes()


# ---------------------------------------------------------------- the stages

def _state_path(project: Project) -> Path:
    return project.dataset / "voice-clone.json"


def _load_checked(project: Project) -> dict[str, float]:
    try:
        return json.loads(_state_path(project).read_text())["checked"]
    except (OSError, ValueError, KeyError):
        return {}


def _write_audit(project: Project, rows: list[tuple[str, str]],
                 durations: dict[str, float]) -> None:
    with project.audit.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "duration", "chars_per_sec", "lang_prob", "text"])
        for cid, text in rows:
            d = durations.get(cid)
            if d:
                w.writerow([f"{cid}.wav", f"{d:.2f}", f"{len(text) / d:.1f}",
                            "", text])


def _duration(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def generate(project: Project, server: Server, voice_id: str,
             sentences: list[str], tier: str = "medium",
             language: str | None = None, voice_name: str | None = None,
             on_progress: Callable[[int, int], None] | None = None) -> dict:
    """Have the clone read every sentence. Resumable."""
    foreign = [p.stem for p in project.wavs.glob("*.wav")
               if not p.stem.startswith("clone_")]
    if foreign:
        raise RuntimeError(
            f"this project already holds {len(foreign)} clips from "
            f"recordings; use a new project for a cloned voice")
    before = project.get("voice_clone") or {}
    if (before.get("voice_id") not in (None, voice_id)
            and any(project.wavs.glob("*.wav"))):
        raise RuntimeError(
            f"this project was built with the voice "
            f"{before.get('voice_name') or before['voice_id']!r}; mixing two "
            f"voices ruins both, so use a new project")
    project.wavs.mkdir(parents=True, exist_ok=True)
    project.set(voice_clone={"voice_id": voice_id, "voice_name": voice_name})

    existing: list[tuple[str, str]] = []
    if project.metadata.exists():
        existing = metadata.read(project.metadata)[0]
    rows = dict(existing)
    quarantined = {p.stem for p in
                   (project.dataset / "quarantine").glob("*.wav")}
    durations = {c: _duration(project.wavs / f"{c}.wav") for c in rows
                 if (project.wavs / f"{c}.wav").exists()}
    rate = TIERS[tier]["sample_rate"]
    made = kept = 0

    def save() -> None:
        ordered = list(rows.items())
        metadata.write(project.metadata, ordered)
        _write_audit(project, ordered, durations)

    try:
        for i, text in enumerate(sentences, 1):
            cid = clip_id(text)
            wav = project.wavs / f"{cid}.wav"
            if cid in quarantined:
                pass            # judged bad before; the same seed repeats it
            elif wav.exists():
                kept += 1
                rows.setdefault(cid, text)   # keep an edited transcript
                durations.setdefault(cid, _duration(wav))
            else:
                durations[cid] = write_clip(
                    server.speak(voice_id, text, rate, language), wav, rate)
                rows[cid] = text
                made += 1
                if made % SAVE_EVERY == 0:
                    save()
            if on_progress:
                on_progress(i, len(sentences))
    finally:
        if rows:
            save()
    return {"clips": len(rows), "generated": made, "kept": kept,
            "total_seconds": round(sum(durations.values()), 1)}


def _words(text: str) -> list[str]:
    return re.sub(r"[^\w\s]|_", "", text.lower().replace("-", " ")).split()


def similarity(expected: str, heard: str) -> float:
    """0..1. Compares words and, spacing aside, letters: a recognizer that
    writes 'wohn zimmer' or misspells a name is not a garbled clip."""
    a, b = _words(expected), _words(heard)
    by_word = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
    by_letter = difflib.SequenceMatcher(None, "".join(a), "".join(b),
                                        autojunk=False).ratio()
    # Letters alone would forgive a missing short word; demand most of both.
    return max(by_word, by_letter - 0.1)


def check(project: Project, language: str,
          transcriber: Callable[[list[Path], str], list[str]],
          threshold: float = MATCH_THRESHOLD, batch: int = 16,
          on_progress: Callable[[int, int], None] | None = None) -> dict:
    """Transcribe unchecked clips, quarantine those that say something else."""
    rows, _ = metadata.read(project.metadata)
    checked = _load_checked(project)
    todo = [(c, t) for c, t in rows
            if c not in checked and (project.wavs / f"{c}.wav").exists()]
    # Shortest first keeps the padding inside a batch small.
    todo.sort(key=lambda r: len(r[1]))
    for start in range(0, len(todo), batch):
        part = todo[start:start + batch]
        heard = transcriber([project.wavs / f"{c}.wav" for c, _ in part],
                            language)
        for (cid, text), said in zip(part, heard, strict=True):
            score = round(similarity(text, said), 3)
            checked[cid] = score
            if score < threshold:
                print(f"mismatch {cid} ({score:.2f})\n  text:  {text}\n"
                      f"  heard: {said}", flush=True)
        _state_path(project).write_text(json.dumps({"checked": checked}))
        if on_progress:
            on_progress(min(start + batch, len(todo)), len(todo))

    newly = {c for c, _ in todo}
    bad = {c for c in newly if checked[c] < threshold}
    if bad:
        plan = clean_mod.Plan()
        plan.quarantine |= bad
        plan.drop_rows |= bad
        for cid in bad:
            plan.reasons[cid] = [f"clone-mismatch {checked[cid]:.2f}"]
        try:
            clean_mod.apply(project, plan)
        except RuntimeError as exc:
            # Forget the verdicts, or a second run would skip these clips.
            for cid in newly:
                checked.pop(cid, None)
            _state_path(project).write_text(json.dumps({"checked": checked}))
            raise RuntimeError(
                f"{len(bad)} of {len(todo)} clips do not match their text. "
                f"That points at the clone, not at single clips: check its "
                f"reference recording and reference text on the voice "
                f"server.") from exc
    return {"checked": len(todo), "mismatches": len(bad)}
