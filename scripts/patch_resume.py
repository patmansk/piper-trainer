"""Build-time patch for piper1-gpl: do not warmstart over a resumed run.

Lightning's CLI merges the hyperparameters stored in --ckpt_path into the
config. For a run that began with --model.warmstart_ckpt these include that
path, so on resume piper copies the base voice over the weights just restored
and the run silently starts over. Overriding the option on the command line
does not help: the stored value wins.

usage: patch_resume.py path/to/piper/train/vits/lightning.py
"""
import sys
from pathlib import Path

HOOK = "    def on_fit_start(self):\n"
GUARD = HOOK + '''        if self.trainer.ckpt_path is not None:   # patched by piper-trainer
            print("resuming: keeping the restored weights", flush=True)
            self._warmstart_ckpt = None
            self._vocoder_warmstart_ckpt = None

'''


def patch(source: str) -> str:
    if (source.count(HOOK) != 1
            or "if self._warmstart_ckpt is not None:" not in source
            or "if self._vocoder_warmstart_ckpt is not None:" not in source):
        raise SystemExit("patch_resume: piper's warmstart changed, "
                         "review the patch")
    return source.replace(HOOK, GUARD)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    path.write_text(patch(path.read_text()))
