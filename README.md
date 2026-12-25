# Frangi-GPU

[![PyPI](https://img.shields.io/pypi/v/frangi-gpu)](https://pypi.org/project/frangi-gpu/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25637107.svg)](https://doi.org/10.5281/zenodo.25637107)

The Frangi vesselness filter in CUDA and C++, for 2D images and 3D volumes. It picks out bright tube-like structures such as blood vessels. It runs on the GPU by default, and there is a CPU version of everything.

My Python package for vessel segmentation and skeletonization is [microvasc](https://github.com/helia77/MicroVasc-Review).

<table>
  <tr>
    <td>Input</td>
    <td>Output (beta = 1, c = 20, scales 1:0.5:3)</td>
  </tr>
  <tr>
    <td><img src="https://raw.githubusercontent.com/helia77/Frangi-GPU/main/brain.bmp" width=300></td>
    <td><img src="https://raw.githubusercontent.com/helia77/Frangi-GPU/main/result.bmp" width=300></td>
  </tr>
</table>

## What you need

- An NVIDIA GPU and the CUDA toolkit
- CMake 3.24 or newer and a C++20 compiler
- For the C++ program, not for the Python package: libjpeg, libpng and X11, with their headers, and
  [TIRA](https://github.com/STIM-Lab/tiralib) at commit `109540e`. Newer TIRA versions renamed some functions and do not build with this code.

I tested it on Linux with CUDA 13.5 and GCC 16.2.

## Python

The 3D filter is also a Python package:

```
pip install frangi-gpu
```

There are no prebuilt wheels yet, so pip compiles the code. This needs the CUDA toolkit and a C++ compiler, but not TIRA or the image libraries. If pip cannot find `nvcc`, add it to the `PATH` or set `CUDA_PATH` to the folder of the toolkit.

To install the latest version from GitHub:

```
pip install git+https://github.com/helia77/Frangi-GPU.git
```

```python
import numpy as np
from frangi_gpu import frangi3d, gpu_available

# a bright tube along x, in (z, y, x) order
z, y, x = np.mgrid[0:64, 0:64, 0:64]
volume = 200 * np.exp(-((y - 32) ** 2 + (z - 32) ** 2) / 8)

out = frangi3d(volume, scales=[1, 2, 3], alpha=0.5, beta=0.5, c=20, use_gpu=gpu_available())
print(out.shape, out[32, 32, 32], out[10, 10, 10])
```

The output is float32 with the same shape. Use `bright=False` for dark vessels, and `border="reflect"` to mirror the volume at the border instead of repeating the edge.

## Build the C++ program

```sh
git clone https://github.com/STIM-Lab/tiralib.git
git -C tiralib checkout 109540e
git clone https://github.com/helia77/Frangi-GPU.git
cd Frangi-GPU
export TIRA_ROOT=$PWD/../tiralib
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

This builds for every GPU type your CUDA version supports. To build only for the card in your machine, add `-DCMAKE_CUDA_ARCHITECTURES=native`.

## Run

```sh
cd build
./tirafrangi
```

The command line program is 2D only. It reads `brain.bmp` from the current folder and writes `result.bmp`. Use `--cpu` to run it on the CPU. The filter settings are at the top of `main` in `frangi.cpp`.

For 3D, call `frangi3` from `frangi.cpp`:

```cpp
// alpha, beta, c, then first scale, last scale, step. The last argument picks the GPU (true) or the CPU (false).
tira::volume<float> out = frangi3(vol, 0.5, 0.5, 20, 1, 3, 0.5, true);
```

To use it without TIRA, call `frangi3_array` from `frangi3.h`, which works on plain float arrays.

The volume has to fit on the GPU. It takes 40 bytes per voxel, so 640 MB for 256^3.

## Test

From the build folder:

```sh
ctest --output-on-failure
```

This runs the 2D and 3D filters on the CPU and the GPU and checks that the results match.

For the Python package, from the repo folder:

```
pip install ".[test]"
pytest
```

## Speed

`frangi3` with 5 scales (1:0.5:3), median of 5 runs, including the copies to and from the GPU:

| Volume | One CPU thread (Core Ultra 7 265K) | GPU (RTX 3090 Ti) |
|---|---|---|
| 128^3 | 0.76 s | 0.018 s |
| 256^3 | 5.85 s | 0.134 s |

The first GPU call in a program is slower (about 0.25 s here) because CUDA has to start up.

## Citation

If you use this code, please cite the original filter and our review paper:

```bibtex
@inproceedings{frangi1998multiscale,
  title     = {Multiscale vessel enhancement filtering},
  author    = {Frangi, Alejandro F. and Niessen, Wiro J. and Vincken, Koen L. and Viergever, Max A.},
  booktitle = {Medical Image Computing and Computer-Assisted Intervention (MICCAI'98)},
  series    = {Lecture Notes in Computer Science},
  pages     = {130--137},
  year      = {1998},
  publisher = {Springer},
  doi       = {10.1007/BFb0056195}
}

@article{goharbavang2025segmentation,
  title   = {Segmentation and modeling of large-scale microvascular networks: a survey},
  author  = {Goharbavang, Helya and Ashitkov, Artem T. and Pillai, Athira and Wythe, Joshua D. and Chen, Guoning and Mayerich, David},
  journal = {Frontiers in Bioinformatics},
  volume  = {5},
  pages   = {1645520},
  year    = {2025},
  doi     = {10.3389/fbinf.2025.1645520}
}
```

## License

MIT, see [LICENSE](https://github.com/helia77/Frangi-GPU/blob/main/LICENSE).
