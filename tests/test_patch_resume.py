import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location(
    "patch_resume",
    Path(__file__).parent.parent / "scripts" / "patch_resume.py")
pr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pr)

SOURCE = '''
class Model:
    def on_fit_start(self):
        self.copied = []
        if self._vocoder_warmstart_ckpt is not None:
            self.copied.append(self._vocoder_warmstart_ckpt)
        if self._warmstart_ckpt is not None:
            self.copied.append(self._warmstart_ckpt)
'''


@pytest.mark.parametrize("ckpt_path,copied", [
    (None, ["base.ckpt"]),       # a new run takes the base voice
    ("last.ckpt", []),           # a resumed one keeps its own weights
])
def test_warmstart_only_for_new_runs(ckpt_path, copied):
    ns: dict = {}
    exec(pr.patch(SOURCE), ns)
    model = ns["Model"]()
    model._warmstart_ckpt = "base.ckpt"
    model._vocoder_warmstart_ckpt = None
    model.trainer = SimpleNamespace(ckpt_path=ckpt_path)
    model.on_fit_start()
    assert model.copied == copied


def test_refuses_changed_source():
    with pytest.raises(SystemExit, match="review the patch"):
        pr.patch("class Model: pass")
