"""Delete ROCm kernels for GPU architectures this image will never run on.

    python3 prune_rocm_kernels.py gfx1100

Runs inside the image build, right after torch is installed. Files whose name
carries no architecture are always kept. Does nothing without an argument or
on wheels without bundled ROCm libraries.
"""
import re
import sys
from pathlib import Path

ARCH_RE = re.compile(r"gfx[0-9a-f]{3,4}")


def prune(torch_dir: Path, keep: str) -> int:
    freed = 0
    for sub in ("lib/rocblas/library", "lib/hipblaslt/library",
                "share/miopen/db"):
        root = torch_dir / sub
        if not root.is_dir():
            continue
        files = [p for p in root.rglob("*") if p.is_file()]
        named = [p for p in files if ARCH_RE.search(p.name)]
        if not any(keep in ARCH_RE.findall(p.name) for p in named):
            print(f"{sub}: no {keep} kernels, leaving it alone")
            continue
        for p in named:
            if keep not in ARCH_RE.findall(p.name):
                freed += p.stat().st_size
                p.unlink()
    return freed


if __name__ == "__main__":
    keep = sys.argv[1] if len(sys.argv) > 1 else ""
    if keep:
        import importlib.util
        spec = importlib.util.find_spec("torch")
        freed = prune(Path(spec.origin).parent, keep)
        print(f"kept {keep}, freed {freed / 1e9:.1f} GB")
