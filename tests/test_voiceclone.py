"""Datasets from a cloned voice, against a real local HTTP server."""
import io
import json
import shutil
import threading
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from piper_trainer import metadata, voiceclone as vc
from piper_trainer.api import stages
from piper_trainer.config import Project

np = pytest.importorskip("numpy")
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None,
                                  reason="ffmpeg not installed")


def wav_bytes(rate=22050, lead=0.5, tone=1.0, tail=0.5) -> bytes:
    t = np.arange(int(rate * tone)) / rate
    a = np.concatenate([np.zeros(int(rate * lead)),
                        np.sin(2 * np.pi * 220 * t) * 12000,
                        np.zeros(int(rate * tail))]).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(a.tobytes())
    return buf.getvalue()


@pytest.fixture
def fake(monkeypatch):
    """A VoiceStudio-like server: API below /elevenlabs, bearer key."""
    state = {"requests": [], "fail": 0, "key": "secret"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, code, body, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/elevenlabs/v1/voices":
                return self.reply(404, b"{}")
            if self.headers.get("Authorization") != f"Bearer {state['key']}":
                return self.reply(401, b"{}")
            self.reply(200, json.dumps({"voices": [
                {"voice_id": "p", "name": "Built in", "category": "premade"},
                {"voice_id": "c", "name": "Hal", "category": "cloned"},
            ]}).encode())

        def do_POST(self):
            body = json.loads(self.rfile.read(
                int(self.headers["Content-Length"])))
            state["requests"].append((self.path, body))
            if state["fail"]:
                state["fail"] -= 1
                return self.reply(503, b"{}")
            self.reply(200, wav_bytes(), "audio/wav")

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(vc, "RETRY_WAIT", 0)
    state["server"] = vc.Server(f"http://127.0.0.1:{srv.server_port}", "secret")
    yield state
    srv.shutdown()


@pytest.fixture
def project(tmp_path):
    p = Project(root=tmp_path / "hal", name="hal")
    p.ensure()
    p.set(name="hal", espeak_voice="de")
    return p


def test_voices_finds_prefix_and_lists_clones_first(fake):
    assert [v["name"] for v in fake["server"].voices()] == ["Hal", "Built in"]


def test_wrong_key_is_named(fake):
    fake["server"].key = "nope"
    with pytest.raises(vc.ServerError, match="refused the API key"):
        fake["server"].voices()


def test_unreachable_server_is_named():
    with pytest.raises(vc.ServerError, match="does not answer"):
        vc.Server("http://127.0.0.1:9").voices()


def test_usable_sentences():
    out, skipped = vc.usable_sentences(
        "Guten  Morgen.\n\nGuten Morgen.\nEs sind 20 Grad.\n...\nÄpfel.\n"
        "Wir sind in St. Petersburg.")
    assert out == ["Guten Morgen.", "Äpfel."]
    assert skipped == 3


def test_bundled_lists_are_fully_usable():
    for family in vc.sentence_lists():
        out, skipped = vc.usable_sentences(vc.bundled_sentences(family))
        assert skipped == 0 and len(out) > 500
    with pytest.raises(RuntimeError, match="no built-in"):
        vc.bundled_sentences("../../etc")


@needs_ffmpeg
def test_generate_writes_a_trainable_dataset(fake, project):
    texts = ["Guten Morgen.", "Das Licht ist an."]
    stats = vc.generate(project, fake["server"], "c", texts, language="de")
    assert stats["generated"] == 2
    rows, problems = metadata.read(project.metadata)
    assert [t for _, t in rows] == texts and not problems
    with wave.open(str(project.wavs / f"{rows[0][0]}.wav")) as w:
        assert (w.getframerate(), w.getnchannels()) == (22050, 1)
        # one second of tone plus padding; the silence around it is gone
        assert 1.15 < w.getnframes() / 22050 < 1.25
    path, body = fake["requests"][0]
    assert path == "/elevenlabs/v1/text-to-speech/c?output_format=wav_22050"
    assert body["language_code"] == "de"


@needs_ffmpeg
def test_generate_resumes_and_survives_a_restart(fake, project):
    vc.generate(project, fake["server"], "c", ["Eins eins."])
    fake["fail"] = 3
    stats = vc.generate(project, fake["server"], "c",
                        ["Eins eins.", "Zwei zwei."])
    assert (stats["generated"], stats["kept"]) == (1, 1)
    assert len(metadata.read(project.metadata)[0]) == 2


@needs_ffmpeg
def test_generate_keeps_finished_clips_when_the_server_dies(fake, project,
                                                            monkeypatch):
    monkeypatch.setattr(vc, "RETRIES", 2)
    real = fake["server"].speak
    calls = []

    def speak(*a, **k):
        calls.append(1)
        if len(calls) > 1:
            fake["fail"] = 99
        return real(*a, **k)

    monkeypatch.setattr(fake["server"], "speak", speak)
    with pytest.raises(vc.ServerError, match="stopped answering"):
        vc.generate(project, fake["server"], "c", ["Eins eins.", "Zwei zwei."])
    assert len(metadata.read(project.metadata)[0]) == 1


@needs_ffmpeg
def test_generate_refuses_to_mix(fake, project):
    vc.generate(project, fake["server"], "c", ["Eins eins."])
    with pytest.raises(RuntimeError, match="mixing two voices"):
        vc.generate(project, fake["server"], "p", ["Eins eins."])
    (project.wavs / "take_001.wav").write_bytes(wav_bytes())
    with pytest.raises(RuntimeError, match="from recordings"):
        vc.generate(project, fake["server"], "c", ["Eins eins."])


def test_similarity():
    s = "Ich habe das Licht im Wohnzimmer eingeschaltet."
    assert vc.similarity(s, s.upper()) == 1
    assert vc.similarity(s, "Ich habe das Licht im Wohn Zimmer eingeschaltet") >= .8
    assert vc.similarity(s, "Ich habe das Licht.") < .8
    assert vc.similarity("Guten Morgen.", "Guten Morgen. Das kann") < .8
    assert vc.similarity(s, "") < .1


def _dataset(project, n):
    rows = [(vc.clip_id(f"Satz {i}"), f"Satz Nummer {'x' * (i + 1)} hier")
            for i in range(n)]
    for cid, _ in rows:
        (project.wavs / f"{cid}.wav").write_bytes(wav_bytes())
    metadata.write(project.metadata, rows)
    return rows


def test_check_sets_garbled_clips_aside_once(project):
    rows = dict(_dataset(project, 10))
    bad = sorted(rows)[0]
    seen = []

    def transcriber(paths, language):
        seen.extend(p.stem for p in paths)
        return ["ganz was anderes" if p.stem == bad else rows[p.stem]
                for p in paths]

    assert vc.check(project, "de", transcriber, batch=4) == {
        "checked": 10, "mismatches": 1}
    assert bad not in dict(metadata.read(project.metadata)[0])
    assert (project.dataset / "quarantine" / f"{bad}.wav").exists()
    assert vc.check(project, "de", transcriber)["checked"] == 0
    assert len(seen) == 10


def test_check_blames_the_clone_when_most_clips_fail(project):
    _dataset(project, 10)

    def deaf(paths, language):
        return [""] * len(paths)

    for _ in range(2):      # the verdict must not be cached as "checked"
        with pytest.raises(RuntimeError, match="reference recording"):
            vc.check(project, "de", deaf)
    assert len(metadata.read(project.metadata)[0]) == 10


def test_stages_go_straight_to_training(project):
    _dataset(project, 3)
    project.set(voice_clone={"voice_id": "c"})
    s = stages.compute(project, [])
    assert [s["stages"][k]["status"] for k in
            ("sources", "prepare", "transcribe")] == ["done"] * 3
    assert s["stages"]["train"]["status"] == "ready"


def test_runner_names_the_missing_server(project, monkeypatch):
    from piper_trainer.api import runner
    monkeypatch.delenv("VOICE_CLONE_URL", raising=False)
    with pytest.raises(RuntimeError, match="VOICE_CLONE_URL"):
        runner._voice_clone(project, {"voice_id": "c"}, lambda *a: None)
