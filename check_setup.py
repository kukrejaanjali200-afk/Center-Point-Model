#!/usr/bin/env python3
"""Check that Python, PyTorch, CUDA and the MMDetection3D libraries are installed correctly."""
import sys

ok = True


def report(name, fn):
    global ok
    try:
        print(f"  OK    {name}: {fn()}")
    except Exception as exc:  # noqa: BLE001 - show any failure to the user
        ok = False
        print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")


print(f"Python {sys.version.split()[0]}")
if sys.version_info[:2] != (3, 10):
    print("  WARN  the tested setup uses Python 3.10")

report("numpy", lambda: __import__("numpy").__version__)


def torch_info():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(f"torch {torch.__version__} is installed but CUDA is not available "
                           "(CPU-only torch, or the NVIDIA driver is too old)")
    return f"{torch.__version__}, CUDA {torch.version.cuda}, GPU: {torch.cuda.get_device_name(0)}"


report("torch + GPU", torch_info)
report("mmengine", lambda: __import__("mmengine").__version__)


def mmcv_info():
    import mmcv
    from mmcv.ops import Voxelization  # noqa: F401  (fails if the CUDA ops are missing)
    return f"{mmcv.__version__} (with CUDA ops)"


report("mmcv", mmcv_info)
report("mmdet", lambda: __import__("mmdet").__version__)
report("mmdet3d", lambda: __import__("mmdet3d").__version__)

print("\nAll good - you can run run_centerpoint.py" if ok else
      "\nSomething is missing - see the Troubleshooting section in README.md")
sys.exit(0 if ok else 1)
