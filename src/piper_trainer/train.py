"""Build and run the piper1-gpl training command."""
from __future__ import annotations

import functools
import json
import subprocess
import sys
from pathlib import Path

from .config import Project, TIERS, voice_stem

DEFAULT_MAX_EPOCHS = 4000


def resolve_max_epochs(checkpoint_epoch: int | None,
                       add_epochs: int | None,
                       max_epochs: int | None) -> int:
    """Effective --trainer.max_epochs from --max-epochs / --add-epochs.

    --add-epochs is relative to the epochs completed. Lightning counts from
    zero, so a checkpoint at epoch 299 has 300 behind it, and 300 more end at
    600. Pure so the CLI and the API share the arithmetic (design doc §1.4).
    """
    if max_epochs is None:
        max_epochs = DEFAULT_MAX_EPOCHS
    if add_epochs is None:
        return max_epochs
    if checkpoint_epoch is None:
        raise RuntimeError(
            "--add-epochs needs a checkpoint with a readable epoch")
    return checkpoint_epoch + 1 + add_epochs


def check_resume_ceiling(checkpoint_epoch: int | None,
                         max_epochs: int) -> None:
    """Refuse a resume that would exit immediately: --ckpt_path restores the
    epoch counter, and max_epochs is an absolute ceiling."""
    if checkpoint_epoch is not None and checkpoint_epoch + 1 >= max_epochs:
        raise RuntimeError(
            f"checkpoint is at epoch {checkpoint_epoch} and max_epochs is "
            f"{max_epochs} — training would exit without doing anything. "
            f"Use --max-epochs {checkpoint_epoch + 2} or higher, or "
            f"--add-epochs N to train N more.")


def checkpoint_epoch(ckpt: Path) -> int | None:
    """Epoch recorded in a Lightning checkpoint, or None if unreadable.

    The UI asks for every checkpoint of a project on each page load, and they
    are close to a gigabyte each: map the file instead of reading it, and
    remember the answer until the file changes."""
    try:
        st = ckpt.stat()
    except OSError:
        return None
    return _epoch_of(str(ckpt), st.st_mtime_ns, st.st_size)


@functools.lru_cache(maxsize=512)
def _epoch_of(ckpt: str, _mtime_ns: int, _size: int) -> int | None:
    import torch

    try:
        data = torch.load(ckpt, map_location="cpu", weights_only=False,
                          mmap=True)
    except Exception:  # noqa: BLE001
        return None
    epoch = data.get("epoch") if isinstance(data, dict) else None
    return int(epoch) if epoch is not None else None


def checkpoint_global_step(ckpt: Path) -> int | None:
    """Global optimizer step count from a Lightning checkpoint, or None.

    The train preview needs it because --trainer.max_steps is a global
    counter too: a resume must preview steps ckpt_global+1..+N, not 1..N,
    or Lightning sees the ceiling already met and exits immediately."""
    import torch

    try:
        data = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001
        return None
    gs = data.get("global_step") if isinstance(data, dict) else None
    return int(gs) if gs is not None else None


def build_command(
    project: Project,
    tier: str = "medium",
    espeak_voice: str = "en-us",
    batch_size: int = 32,
    max_epochs: int = 4000,
    num_workers: int = 8,
    warmstart: Path | None = None,
    resume: Path | None = None,
    validation_split: float = 0.02,
    precision: str = "32-true",
    accelerator: str = "gpu",
    check_val_every_n_epoch: int = 25,
    voice_name: str | None = None,
    runs_dir: Path | None = None,
) -> list[str]:
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}")
    spec = TIERS[tier]
    name = voice_name or voice_stem(project.name, tier, espeak_voice)
    # The train preview redirects Lightning's output tree into
    # work/preview/train/<id>/ (§2.1); full runs keep project.runs(tier).
    rd = runs_dir or project.runs(tier)

    cmd = [
        sys.executable, "-m", "piper.train", "fit",
        "--data.voice_name", name,
        "--data.csv_path", str(project.metadata),
        "--data.audio_dir", str(project.wavs),
        "--data.espeak_voice", espeak_voice,
        "--data.cache_dir", str(project.cache(tier)),
        "--data.config_path", str(project.out / f"{project.name}-{tier}.config.json"),
        "--data.batch_size", str(batch_size),
        "--data.num_workers", str(num_workers),
        # auditok already applied uniform padding; don't let the trainer
        # re-trim it with its own 0.25s default
        "--data.trim_silence", "false",
        "--data.validation_split", str(validation_split),
        "--model.sample_rate", str(spec["sample_rate"]),
        "--trainer.accelerator", accelerator,
        "--trainer.devices", "1",
        # fp32: gfx1151 has known bf16 bugs, and VITS is small enough that
        # mixed precision buys little
        "--trainer.precision", precision,
        "--trainer.max_epochs", str(max_epochs),
        "--trainer.check_val_every_n_epoch", str(check_val_every_n_epoch),
        # without this, lightning_logs/ lands in the launch directory
        "--trainer.default_root_dir", str(rd),
        # CSV logger instead of the TensorBoard default: metrics.csv is
        # the live loss curve's data source (§6.4 — the progress bar
        # carries no loss values). Same save_dir/name/version tree as the
        # default, so checkpoint discovery is untouched.
        "--trainer.logger", "CSVLogger",
        "--trainer.logger.dict_kwargs", json.dumps({"save_dir": str(rd)}),
    ]

    # Lightning logs every 50 steps and warns when an epoch has fewer
    # batches than that (an 84-clip baseline at batch 32 is 2 steps per
    # epoch). Scale the interval to the dataset: step metrics still land
    # in metrics.csv and the warning cannot be mistaken for a crash.
    try:
        n_rows = sum(1 for line in project.metadata.read_text(
            errors="replace").splitlines() if line.strip())
    except OSError:
        n_rows = 0
    steps_per_epoch = max(
        1, int(n_rows * (1 - validation_split)) // max(1, batch_size))
    if steps_per_epoch < 50:
        cmd += ["--trainer.log_every_n_steps", str(steps_per_epoch)]

    for key, value in spec["model_args"].items():
        cmd += [f"--model.{key}", value]

    if resume:
        # Lightning resume: restores optimizer state AND the epoch counter,
        # so max_epochs must exceed the checkpoint's epoch.
        cmd += ["--ckpt_path", str(resume)]
    elif warmstart:
        # weights-only; starts the epoch count at zero. The right choice when
        # fine-tuning from a different voice.
        cmd += ["--model.warmstart_ckpt", str(warmstart)]

    return cmd


def latest_checkpoint(project: Project, tier: str) -> Path | None:
    runs = project.runs(tier)
    if not runs.exists():
        return None
    cands = sorted(runs.glob("lightning_logs/version_*/checkpoints/*.ckpt"),
                   key=lambda p: p.stat().st_mtime)
    if not cands:
        return None
    last = [c for c in cands if c.name == "last.ckpt"]
    return last[-1] if last else cands[-1]


def run(cmd: list[str], cwd: Path | None = None,
        tail: list[str] | None = None) -> int:
    """Run the trainer, relaying its output live to ours.

    With `tail`, the last ~8 KiB of output are also appended to that
    list (as one string), so a failed exit can be diagnosed — CUDA OOM
    names its cause at the very end of a long traceback — without
    re-reading the log. Without it, behaviour is the plain inherited-
    stdout call.
    """
    print(" \\\n  ".join(cmd), flush=True)
    if tail is None:
        return subprocess.call(cmd, cwd=str(cwd) if cwd else None)
    proc = subprocess.Popen(
        cmd, cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert proc.stdout is not None
    tail.clear()
    kept = bytearray()
    while True:
        chunk = proc.stdout.read(1 << 12)
        if not chunk:
            break
        sys.stdout.buffer.write(chunk)
        sys.stdout.buffer.flush()
        kept.extend(chunk)
        del kept[:-8192]
    proc.stdout.close()
    code = proc.wait()
    tail.append(kept.decode("utf-8", errors="replace"))
    return code


def oom_hint(tail: list[str]) -> str | None:
    """An actionable message when the captured output ends in a CUDA
    out-of-memory traceback — the default 'exited with code 1' hides a
    fixable dial behind what reads as a crash."""
    text = "".join(tail)
    if "training diverged:" in text:    # scripts/patch_nan_guard.py
        return ("training diverged: the numbers became invalid (NaN) and did "
                "not recover. The last checkpoint is still good — continue "
                "this run from it")
    if "OutOfMemoryError" not in text:
        return None
    return ("CUDA out of memory: this batch size does not fit the GPU — "
            "run again with a smaller batch size (try 16, then 8) or a "
            "lower tier")
