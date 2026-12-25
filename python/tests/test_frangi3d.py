import os
import re
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from frangi_gpu import frangi3d, gpu_available

PARAMS = dict(scales=[1, 2, 3], alpha=0.5, beta=0.5, c=20)
OPTIONS = [(border, bright) for border in ("nearest", "reflect") for bright in (True, False)]
TOL = 1e-5  # same as test_gpu_cpu.cpp

needs_gpu = pytest.mark.skipif(not gpu_available(), reason="no GPU")
devices = pytest.mark.parametrize("use_gpu", [False, pytest.param(True, marks=needs_gpu)])


@pytest.fixture(scope="module")
def volume():
    """The volume of test_gpu_cpu.cpp: two tubes and a blob, 32 x 40 x 48 in (z, y, x)."""
    z, y, x = np.mgrid[0:32, 0:40, 0:48].astype(np.float32)
    t = ((x - 24) + 2 * (y - 20) + 3 * (z - 16)) / np.sqrt(14)
    v = 200 * np.exp(-((y - 10) ** 2 + (z - 9) ** 2) / 8)
    v += 150 * np.exp(-((x - 24) ** 2 + (y - 20) ** 2 + (z - 16) ** 2 - t ** 2) / 4.5)
    v += 200 * np.exp(-((x - 38) ** 2 + (y - 28) ** 2 + (z - 20) ** 2) / 18)
    return v.astype(np.float32)


@needs_gpu
@pytest.mark.parametrize("border, bright", OPTIONS)
def test_cpu_and_gpu_agree(volume, border, bright):
    cpu = frangi3d(volume, **PARAMS, border=border, bright=bright, use_gpu=False)
    gpu = frangi3d(volume, **PARAMS, border=border, bright=bright, use_gpu=True)
    assert cpu.max() > 0.1
    assert np.abs(cpu - gpu).max() <= TOL


# values from the C++ build (frangi3_array, CPU) at VOXELS, and the mean of the whole volume
VOXELS = [(9, 10, 24), (16, 20, 24), (20, 28, 38), (9, 10, 0), (0, 10, 24), (31, 30, 29), (0, 9, 19)]
CPP = {
    ("nearest", True): ([0.770580, 0.820738, 0.121087, 0.862989, 0, 0.685687, 0.675072], 0.02101534),
    ("nearest", False): ([0, 0, 0, 0, 0.043085, 0, 0], 0.00157298),
    ("reflect", True): ([0.770648, 0.820738, 0.121161, 0.862989, 0, 0.528561, 0.496295], 0.02093059),
    ("reflect", False): ([0, 0, 0, 0, 0.048529, 0, 0], 0.00190474),
}


@devices
@pytest.mark.parametrize("border, bright", OPTIONS)
def test_same_numbers_as_cpp(volume, border, bright, use_gpu):
    out = frangi3d(volume, **PARAMS, border=border, bright=bright, use_gpu=use_gpu)
    values, mean = CPP[border, bright]
    assert [out[v] for v in VOXELS] == pytest.approx(values, abs=TOL)
    assert out.mean(dtype=float) == pytest.approx(mean, abs=1e-7)


@devices
def test_shape_type_and_axis_order(volume, use_gpu):
    before = volume.copy()
    out = frangi3d(volume, **PARAMS, use_gpu=use_gpu)
    assert out.shape == volume.shape and out.dtype == np.float32
    assert np.array_equal(volume, before)
    # turning the input turns the output, also when the array is not contiguous
    turned = frangi3d(volume.transpose(2, 0, 1), **PARAMS, use_gpu=use_gpu)
    assert np.abs(turned - out.transpose(2, 0, 1)).max() <= TOL
    assert np.array_equal(frangi3d(volume.astype(np.float64), **PARAMS, use_gpu=use_gpu), out)
    ints = volume.astype(np.uint8)
    assert np.array_equal(frangi3d(ints, **PARAMS, use_gpu=use_gpu),
                          frangi3d(ints.astype(np.float32), **PARAMS, use_gpu=use_gpu))


def test_single_scale_and_defaults(volume):
    a = frangi3d(volume, 2, 0.5, 0.5, 20, use_gpu=False)
    b = frangi3d(volume, [2.0], 0.5, 0.5, 20, border="nearest", bright=True, use_gpu=False)
    assert np.array_equal(a, b)


@devices
@pytest.mark.parametrize("change", [
    dict(volume=np.zeros((5, 5))), dict(volume=np.zeros((0, 5, 5))), dict(volume=np.zeros((5, 5, 5), complex)),
    dict(scales=[]), dict(scales=[1, 0]), dict(scales=[-1]), dict(scales=[np.nan]), dict(scales=[[1, 2]]),
    dict(alpha=-1), dict(beta=np.nan), dict(c=-20), dict(border="wrap"),
])
def test_bad_arguments(change, use_gpu):
    args = {"volume": np.zeros((5, 6, 7)), **PARAMS, **change}
    with pytest.raises(ValueError):
        frangi3d(**args, use_gpu=use_gpu)


def too_big():
    """Ask for more memory than any GPU has, return the free GPU memory (MB) from the message."""
    try:
        volume = np.zeros((2000, 2000, 2000), np.float32)  # 32 GB that is never touched
    except MemoryError:
        pytest.skip("not enough RAM for this test")
    with pytest.raises(MemoryError, match="not enough GPU memory") as error:
        frangi3d(volume, **PARAMS)
    return int(re.search(r"(\d+) MB free", str(error.value)).group(1))


@needs_gpu
def test_memory_error_leaks_nothing(volume):
    first = frangi3d(volume, **PARAMS)
    big = np.zeros((128, 128, 128), np.float32)  # 80 MB on the GPU
    for _ in range(3):  # another program can take GPU memory once, a leak shows every time
        free = too_big()
        for _ in range(5):
            frangi3d(big, **PARAMS)
            too_big()
        lost = free - too_big()
        if lost < 100:
            break
    assert lost < 100
    assert np.array_equal(frangi3d(volume, **PARAMS), first)


def test_without_gpu():
    """In a new process with every GPU hidden: import and CPU work, use_gpu=True is a RuntimeError."""
    code = """
import numpy as np, frangi_gpu
v = np.random.default_rng(0).random((8, 9, 10))
assert frangi_gpu.gpu_available() is False
for _ in range(2):
    try:
        frangi_gpu.frangi3d(v, [1], 0.5, 0.5, 1)
    except RuntimeError:
        pass
    else:
        raise SystemExit("no RuntimeError")
assert frangi_gpu.frangi3d(v, [1], 0.5, 0.5, 1, use_gpu=False).shape == v.shape
"""
    subprocess.run([sys.executable, "-c", code], check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})


def test_other_threads_run():
    """The GIL is released, so this thread keeps running during the filter."""
    volume = np.zeros((100, 100, 100), np.float32)
    worker = threading.Thread(target=frangi3d, args=(volume, [1, 2, 3], 0.5, 0.5, 20), kwargs=dict(use_gpu=False))
    worker.start()
    ticks = 0
    while worker.is_alive():
        time.sleep(0.001)
        ticks += 1
    assert ticks > 10
