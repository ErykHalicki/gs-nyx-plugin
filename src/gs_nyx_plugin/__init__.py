"""Nyx Genesis Plugin - GPU-accelerated rendering for Genesis simulation."""

from ._version import __version__

try:
    import torch  # noqa: F401
except ImportError as e:
    raise ImportError(
        "'torch' module not available. Please install pytorch manually: "
        "https://pytorch.org/get-started/locally/"
    ) from e

__all__ = ["__version__"]
