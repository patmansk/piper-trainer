"""Hand a finished voice to the host for installation in Home Assistant.

The container deliberately holds no credentials for the smart home. It drops
a request into <workspace>/.deploy/requests; the unit in
contrib/homeassistant, running as the user on the host, copies the files and
answers in <workspace>/.deploy/results. HOMEASSISTANT_DEPLOY (set by the
launcher when that unit is installed) enables the button.
"""
from __future__ import annotations

import json
import os
import secrets
import time
from pathlib import Path

TIMEOUT = 180.0


class DeployError(RuntimeError):
    pass


def available(workspace: Path) -> bool:
    return os.environ.get("HOMEASSISTANT_DEPLOY", "").lower() in (
        "1", "true", "yes")


def deploy(workspace: Path, onnx: Path, config: Path,
           timeout: float = TIMEOUT, poll: float = 0.5) -> dict:
    if not available(workspace):
        raise DeployError("installing in Home Assistant is not set up")
    base = workspace / ".deploy"
    requests, results = base / "requests", base / "results"
    requests.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    rid = secrets.token_hex(8)
    # Workspace-relative: the host mounts the volume somewhere else.
    body = {"id": rid, "files": [str(p.relative_to(workspace))
                                 for p in (onnx, config)]}
    tmp = base / f"{rid}.tmp"
    tmp.write_text(json.dumps(body))
    request = requests / f"{rid}.json"
    tmp.replace(request)

    answer = results / f"{rid}.json"
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if answer.exists():
            result = json.loads(answer.read_text())
            answer.unlink()
            if not result.get("ok"):
                raise DeployError(result.get("message") or "unknown error")
            return {"message": result.get("message") or "installed"}
        time.sleep(poll)
    request.unlink(missing_ok=True)
    raise DeployError("the host did not answer; is the "
                      "piper-trainer-deploy unit running?")
