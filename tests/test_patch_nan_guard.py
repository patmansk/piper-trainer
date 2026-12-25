import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "patch_nan_guard",
    Path(__file__).parent.parent / "scripts" / "patch_nan_guard.py")
png = importlib.util.module_from_spec(spec)
spec.loader.exec_module(png)

SOURCE = '''
import torch

class Model:
    current_epoch = 3

    def training_step(self, opt_g, opt_d):
        opt_g.step()
        opt_d.step()
'''


def test_refuses_changed_source():
    with pytest.raises(SystemExit, match="review the patch"):
        png.patch(SOURCE.replace("opt_d.step()", "opt_d.step(None)"))


def test_skips_bad_steps_and_stops_when_they_persist():
    torch = pytest.importorskip("torch")
    ns: dict = {}
    exec(png.patch(SOURCE), ns)
    model = ns["Model"]()
    g, d = (torch.nn.Parameter(torch.ones(2)) for _ in range(2))
    opts = [torch.optim.SGD([p], lr=0.1) for p in (g, d)]
    d.grad = torch.ones(2)

    g.grad = torch.tensor([1.0, float("nan")])
    model.training_step(*opts)
    assert g.tolist() == [1.0, 1.0]           # untouched
    assert d.tolist() == pytest.approx([0.9, 0.9])

    g.grad = torch.ones(2)
    model.training_step(*opts)                # a good step resets the count
    assert g.tolist() == pytest.approx([0.9, 0.9])

    g.grad = torch.full((2,), float("inf"))
    for _ in range(19):
        model.training_step(*opts)
    with pytest.raises(RuntimeError, match=png.MESSAGE):
        model.training_step(*opts)
