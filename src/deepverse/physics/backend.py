"""Compute backend & device resolution (NumPy CPU default + optional PyTorch CPU/CUDA).

Keeping ``torch`` strictly optional ensures lightweight installs work everywhere while
delivering multi-threaded PyTorch CPU and NVIDIA CUDA GPU acceleration when available.
"""

from __future__ import annotations

from typing import Any, Literal

import math

BackendName = Literal["auto", "numpy", "torch"]
DTypeName = Literal["complex64", "complex128"]


def torch_dtypes(dtype: DTypeName) -> tuple[Any, Any]:
    """Return ``(complex_dtype, real_dtype)`` PyTorch dtypes for ``dtype``."""
    torch = require_torch()
    if dtype == "complex64":
        return torch.complex64, torch.float32
    if dtype == "complex128":
        return torch.complex128, torch.float64
    raise ValueError(f"Unsupported complex dtype {dtype!r}; expected 'complex64' or 'complex128'.")


def cycles_to_wrapped_phase_torch(cycles: Any, real_dtype: Any) -> Any:
    """Convert float64 phase cycles to radians wrapped to ``[0, 2*pi)`` before float32 cast.

    Preserves full carrier-frequency phase precision (~1e-7 rad) even when ``cycles``
    reaches ``10^6..10^9`` at 60-77 GHz and output precision is ``float32``/``complex64``.
    """
    torch = require_torch()
    two_pi = 2.0 * math.pi
    if real_dtype == torch.float32:
        return (two_pi * (cycles - torch.floor(cycles))).to(torch.float32)
    return two_pi * cycles


def is_torch_available() -> bool:
    """Return True if PyTorch is importable in the current environment."""
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def is_cuda_available() -> bool:
    """Return True if PyTorch is installed and a CUDA GPU is available."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def require_torch() -> Any:
    """Import and return ``torch`` or raise an actionable installation hint."""
    try:
        import torch

        return torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for GPU (device='cuda') or backend='torch' synthesis.\n"
            "Install PyTorch for your platform from https://pytorch.org/get-started/locally/ "
            "(recommended for CUDA on Windows/Linux), or run `pip install DeepVerse[gpu]`."
        ) from exc


def resolve_backend_and_device(
    device: str = "cpu",
    backend: BackendName = "auto",
) -> tuple[Literal["numpy", "torch"], str]:
    """Resolve ``(backend, device)`` cleanly with zero unnecessary PyTorch imports.

    Rules:
    - ``device="cpu", backend="auto"`` -> ``("numpy", "cpu")`` (does NOT import torch!)
    - ``device="cpu", backend="torch"`` -> ``("torch", "cpu")`` (multi-threaded PyTorch CPU)
    - ``device="auto"`` -> ``("torch", "cuda")`` if CUDA is available (unless ``backend="numpy"``),
      otherwise ``("numpy", "cpu")`` (or ``("torch", "cpu")`` when ``backend="torch"``).
    - ``device="cuda"`` or ``"cuda:N"`` -> ``("torch", device)`` (validates CUDA availability).
    """
    dev = device.strip().lower()
    if backend not in ("auto", "numpy", "torch"):
        raise ValueError(f"backend must be 'auto', 'numpy', or 'torch', got {backend!r}.")

    if dev == "cpu":
        if backend == "torch":
            require_torch()
            return "torch", "cpu"
        return "numpy", "cpu"

    if dev == "auto":
        if backend == "numpy":
            return "numpy", "cpu"
        if is_cuda_available():
            return "torch", "cuda"
        if backend == "torch":
            require_torch()
            return "torch", "cpu"
        return "numpy", "cpu"

    if dev == "cuda" or dev.startswith("cuda:"):
        if backend == "numpy":
            raise ValueError(
                f"backend='numpy' does not support device={device!r}; "
                "use backend='auto' or backend='torch'."
            )
        torch = require_torch()
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested device={device!r}, but torch.cuda.is_available() is False. "
                "Install a CUDA-enabled PyTorch wheel or use device='cpu' / device='auto'."
            )
        return "torch", dev

    raise ValueError(
        f"Unsupported device {device!r}. Supported values: 'auto', 'cpu', 'cuda', 'cuda:<idx>'."
    )
