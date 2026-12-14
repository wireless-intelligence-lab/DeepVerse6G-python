"""Compute backend & device resolution (NumPy CPU default + optional PyTorch CPU/CUDA).

Keeping ``torch`` strictly optional ensures lightweight installs work everywhere while
delivering multi-threaded PyTorch CPU and NVIDIA CUDA GPU acceleration when available.
"""

from __future__ import annotations

from typing import Any, Literal

BackendName = Literal["auto", "numpy", "torch"]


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
