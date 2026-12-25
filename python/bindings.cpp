// Python bindings of the 3D filter, used through python/frangi_gpu/__init__.py
#include<stdexcept>
#include<pybind11/numpy.h>
#include<pybind11/pybind11.h>
#include<pybind11/stl.h>
#include"../frangi3.h"

namespace py = pybind11;
using Volume = py::array_t<float, py::array::c_style | py::array::forcecast>;

// The exceptions of frangi3_array become ValueError (std::invalid_argument),
// MemoryError (GpuMemoryError, a std::bad_alloc) and RuntimeError in Python.
static Volume frangi3d(const Volume& volume, const std::vector<float>& scales, float alpha, float beta, float c,
	bool reflect, bool bright, bool use_gpu) {
	if (volume.ndim() != 3)
		throw std::invalid_argument("the volume must have 3 dimensions, got " + std::to_string(volume.ndim()));
	for (int i = 0; i < 3; i++)
		if (volume.shape(i) > (1 << 30))
			throw std::invalid_argument("the volume is too long along axis " + std::to_string(i));

	int Z = (int)volume.shape(0), Y = (int)volume.shape(1), X = (int)volume.shape(2);
	Volume out({ Z, Y, X });
	const float* in = volume.data();
	float* result = out.mutable_data();
	{
		py::gil_scoped_release release;
		frangi3_array(in, result, X, Y, Z, scales, alpha, beta, c,
			reflect ? Border::reflect : Border::nearest, bright, use_gpu);
	}
	return out;
}

PYBIND11_MODULE(_core, m) {
	m.def("frangi3d", &frangi3d);
	m.def("gpu_available", &gpu_available);
}
