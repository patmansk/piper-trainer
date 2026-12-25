"""Build-time patch for piper1-gpl: survive a non-finite training step.

Piper steps its optimizers unconditionally. One NaN/inf gradient writes NaN
into every weight; the run then trains garbage until validation asserts in
transforms.py, up to 25 epochs later. With this patch such a step is skipped.
If steps stay bad, the weights are beyond saving and the run stops at once,
with the last checkpoint still good.

usage: patch_nan_guard.py path/to/piper/train/vits/lightning.py
"""
import sys
from pathlib import Path

MESSAGE = "training diverged: no usable gradient"

GUARD = '''
    def _guarded_step(self, optimizer, name: str) -> None:
        """Step only on finite gradients (patched in by piper-trainer)."""
        grads = [p.grad for group in optimizer.param_groups
                 for p in group["params"] if p.grad is not None]
        norms = torch.stack([g.detach().norm() for g in grads])
        streaks = self.__dict__.setdefault("_bad_steps", {})
        if torch.isfinite(norms).all():
            optimizer.step()
            streaks[name] = 0
            return
        streaks[name] = streaks.get(name, 0) + 1
        print(f"\\nskipped a non-finite {name} step in epoch "
              f"{self.current_epoch}", flush=True)
        if streaks[name] >= 20:
            raise RuntimeError(
                f"MESSAGE in {streaks[name]} steps in a row ({name})")

    def training_step('''.replace("MESSAGE", MESSAGE)


def patch(source: str) -> str:
    for needle in ("        opt_g.step()\n", "        opt_d.step()\n",
                   "\n    def training_step(", "\nimport torch\n"):
        if source.count(needle) != 1:
            raise SystemExit(f"patch_nan_guard: expected {needle!r} once; "
                             f"piper's training step changed, review the patch")
    return (source
            .replace("opt_g.step()", 'self._guarded_step(opt_g, "generator")')
            .replace("opt_d.step()", 'self._guarded_step(opt_d, "discriminator")')
            .replace("\n    def training_step(", GUARD))


if __name__ == "__main__":
    path = Path(sys.argv[1])
    path.write_text(patch(path.read_text()))
