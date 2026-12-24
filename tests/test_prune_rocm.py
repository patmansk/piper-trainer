import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "prune", Path(__file__).parents[1] / "scripts/prune_rocm_kernels.py")
prune = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prune)


def test_keeps_one_arch_and_everything_unnamed(tmp_path):
    lib = tmp_path / "lib/rocblas/library"
    lib.mkdir(parents=True)
    for n in ("K_gfx1100.co", "K_gfx90a.co", "K_gfx1101.co", "Common.dat"):
        (lib / n).write_text("x")
    db = tmp_path / "share/miopen/db"
    db.mkdir(parents=True)
    (db / "gfx90a.db.txt").write_text("x")
    assert prune.prune(tmp_path, "gfx1100") == 2
    assert sorted(p.name for p in lib.iterdir()) == ["Common.dat",
                                                     "K_gfx1100.co"]
    # nothing for our card in there: do not empty a directory blindly
    assert list(db.iterdir())
