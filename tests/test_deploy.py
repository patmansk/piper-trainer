"""The container half of the Home Assistant button, and the host script."""
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest

from piper_trainer.api import deploy

SCRIPT = (Path(__file__).parents[1]
          / "contrib/homeassistant/piper-trainer-deploy")


@pytest.fixture
def voice(tmp_path, monkeypatch):
    monkeypatch.setenv("HOMEASSISTANT_DEPLOY", "1")
    ws = tmp_path / "ws"
    out = ws / "hal" / "out"
    out.mkdir(parents=True)
    onnx, cfg = out / "hal-medium.onnx", out / "hal-medium.onnx.json"
    onnx.write_bytes(b"model")
    cfg.write_text("{}")
    return ws, onnx, cfg


def host(ws, answer):
    def run():
        req = ws / ".deploy" / "requests"
        while not (found := list(req.glob("*.json"))):
            time.sleep(0.01)
        answer(json.loads(found[0].read_text()))
    threading.Thread(target=run, daemon=True).start()


def test_round_trip(voice):
    ws, onnx, cfg = voice

    def answer(body):
        assert body["files"] == ["hal/out/hal-medium.onnx",
                                 "hal/out/hal-medium.onnx.json"]
        (ws / ".deploy/results" / f"{body['id']}.json").write_text(
            '{"ok": true, "message": "installed"}')

    host(ws, answer)
    assert deploy.deploy(ws, onnx, cfg, timeout=5, poll=.01) == {
        "message": "installed"}


def test_timeout_withdraws_the_request(voice):
    ws, onnx, cfg = voice
    with pytest.raises(deploy.DeployError, match="did not answer"):
        deploy.deploy(ws, onnx, cfg, timeout=.05, poll=.01)
    assert not list((ws / ".deploy/requests").iterdir())


def test_disabled_without_launcher(voice, monkeypatch):
    monkeypatch.delenv("HOMEASSISTANT_DEPLOY")
    with pytest.raises(deploy.DeployError, match="not set up"):
        deploy.deploy(*voice)


@pytest.mark.skipif(not all(map(shutil.which, ("bash", "jq", "realpath"))),
                    reason="needs bash, jq and realpath")
def test_host_script_installs_voices_and_refuses_the_rest(voice, tmp_path):
    ws, onnx, cfg = voice
    # ssh runs the remote command locally; sudo and curl are stand-ins
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    for name, body in {"ssh": 'exec bash -c "${@: -1}"', "sudo": 'exec "$@"',
                       "curl": "cat >/dev/null", "sleep": ":"}.items():
        (bin_ / name).write_text(f"#!/usr/bin/env bash\n{body}\n")
        (bin_ / name).chmod(0o755)
    target = tmp_path / "share"
    token = tmp_path / "token"
    token.write_text("t")
    conf = tmp_path / "ha.conf"
    conf.write_text(f"WORKSPACE={ws}\nHA_SSH=ha\nHA_VOICE_DIR={target}\n"
                    f"HA_URL=http://ha\nHA_TOKEN_FILE={token}\n")
    outside = tmp_path / "secret.onnx"
    outside.write_text("secret")
    (onnx.parent / "link.onnx").symlink_to(outside)

    def ask(rid, files):
        req = ws / ".deploy/requests"
        req.mkdir(parents=True, exist_ok=True)
        (req / f"{rid}.json").write_text(json.dumps({"id": rid,
                                                     "files": files}))
        subprocess.run([str(SCRIPT), str(conf)], check=True, env={
            **os.environ, "PATH": f"{bin_}:{os.environ['PATH']}"})
        return json.loads((ws / f".deploy/results/{rid}.json").read_text())

    assert ask("a" * 16, ["hal/out/hal-medium.onnx",
                          "hal/out/hal-medium.onnx.json"])["ok"]
    assert (target / "hal-medium.onnx").read_bytes() == b"model"
    for bad in ("../secret.onnx", "hal/out/link.onnx", "hal/project.json",
                "hal/out/nope.onnx"):
        answer = ask("b" * 16, [bad])
        assert not answer["ok"] and "refused" in answer["message"]
    assert sorted(p.name for p in target.iterdir()) == [
        "hal-medium.onnx", "hal-medium.onnx.json"]
    assert not list((ws / ".deploy/requests").iterdir())
