"""Check what this machine offers for the heavier parts of the project.

    python -m hpr.check_gpu

Reports the Python and NumPy versions, CPU cores (used for parallel batch
runs), whether PyTorch is installed and can use a CUDA GPU (for the optional
neural trajectory predictor), the GPU name and memory, a short speed test,
and whether MetaDrive (3D physics) and SUMO netconvert (real road maps) are
available. Nothing here is required: every module runs on the CPU alone.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import time


def _line(name: str, value: str) -> None:
    print(f"  {name:<22s} {value}")


def _torch_report() -> bool:
    if importlib.util.find_spec("torch") is None:
        _line("PyTorch", "not installed (optional; see docs/modules/prediction.md for the CUDA install command)")
        return False
    import torch

    _line("PyTorch", torch.__version__)
    if not torch.cuda.is_available():
        built = getattr(torch.version, "cuda", None)
        _line("CUDA", "not available" + ("" if built else " (this is a CPU-only PyTorch build)"))
        return False
    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    _line("CUDA", f"{torch.version.cuda}, {torch.cuda.device_count()} device(s)")
    _line("GPU", f"{props.name}, {props.total_memory / 2**30:.1f} GB, compute {props.major}.{props.minor}")

    n = 2048
    a_cpu = torch.randn(n, n)
    t0 = time.perf_counter()
    for _ in range(5):
        a_cpu @ a_cpu
    cpu = (time.perf_counter() - t0) / 5
    a_gpu = a_cpu.cuda()
    a_gpu @ a_gpu
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        a_gpu @ a_gpu
    torch.cuda.synchronize()
    gpu = (time.perf_counter() - t0) / 20
    _line("Speed test", f"{n}x{n} matrix product: CPU {cpu * 1000:.0f} ms, GPU {gpu * 1000:.1f} ms "
                        f"({cpu / gpu:.0f}x faster)")
    return True


def _nvidia_smi() -> None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        _line("nvidia-smi", "not found (no NVIDIA driver on PATH)")
        return
    try:
        out = subprocess.run([exe, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        out = f"failed: {exc}"
    _line("nvidia-smi", out or "no GPU listed")


def _netconvert() -> str:
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
        from osm_to_net import find_netconvert   # type: ignore
        return find_netconvert()
    except (Exception, SystemExit):           # the script exits when it finds none
        return shutil.which("netconvert") or "not found (pip install eclipse-sumo)"


def main() -> int:
    import numpy as np

    print("System")
    _line("Python", f"{platform.python_version()} ({platform.system()} {platform.machine()})")
    _line("NumPy", np.__version__)
    _line("CPU cores", f"{os.cpu_count()} (batch runs use one process per core)")
    print("GPU")
    has_gpu = _torch_report()
    if not has_gpu:
        _nvidia_smi()
    print("Optional tools")
    _line("MetaDrive", "installed" if importlib.util.find_spec("metadrive") else "not installed (pip install metadrive-simulator)")
    _line("SUMO netconvert", _netconvert())
    print()
    print("GPU ready for the neural predictor." if has_gpu else
          "Running on CPU only. Everything works; the neural predictor will train more slowly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
