"""3D Frangi vesselness filter on the GPU (CUDA), with a CPU version."""
import numpy as np

from . import _core

__version__ = "0.1.0"
__all__ = ["frangi3d", "gpu_available"]


def gpu_available():
    """True if there is an NVIDIA GPU that CUDA can use."""
    return _core.gpu_available()


def frangi3d(volume, scales, alpha, beta, c, border="nearest", bright=True, use_gpu=True):
    """
    Frangi vesselness of a 3D volume, the maximum over the scales.

    Args:
        volume: Array in (z, y, x) order. It is converted to float32.
        scales: Gaussian sigmas in voxels, a list or a single number.
        alpha: Weight of |lambda2| / |lambda3| (plate or line).
        beta: Weight of |lambda1| / sqrt(|lambda2 * lambda3|) (blob or line).
        c: Weight of sqrt(lambda1^2 + lambda2^2 + lambda3^2), depends on the gray values.
            For alpha, beta and c, 0 is replaced by a tiny positive value.
        border: 'nearest' repeats the edge voxels, 'reflect' mirrors the volume. Both are the
            same as in scipy.ndimage.
        bright: True for bright vessels on a dark background, False for dark vessels.
        use_gpu: False runs on the CPU, on one thread.

    Returns:
        float32 vesselness in [0, 1], same shape as the volume.

    Raises:
        ValueError: If an argument is not valid.
        MemoryError: If the volume does not fit in the free GPU memory (40 bytes per voxel).
        RuntimeError: If CUDA reports another error, for example when there is no GPU.
    """
    if border not in ("nearest", "reflect"):
        raise ValueError(f"border must be 'nearest' or 'reflect', got {border!r}")
    volume = np.asarray(volume)
    if volume.dtype.kind not in "buif":
        raise ValueError(f"the volume must hold real numbers, got {volume.dtype}")
    scales = np.atleast_1d(np.asarray(scales, dtype=float))
    if scales.ndim != 1:
        raise ValueError("scales must be a number or a flat list")
    return _core.frangi3d(volume, scales.tolist(), alpha, beta, c, border == "reflect", bool(bright), bool(use_gpu))
