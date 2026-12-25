// CPU path of the 3D Frangi filter, and the entry points for both paths
#include<algorithm>
#include<cfloat>
#include<stdexcept>
#include"frangi3.h"

// half width of the kernels, the Gaussian is cut at 4 sigma
int kernel_half(float scale) {
	return (int)ceil(4 * scale);
}

// 1D Gaussian (k[0]) and its first (k[1]) and second (k[2]) derivative, 2 * kernel_half(scale) + 1 values each.
// The 3D Hessian kernels are products of these. k[1] is not flipped, like the 2D kernels.
std::vector<std::vector<float>> make_kernels1(float scale) {
	int h = kernel_half(scale);
	int n = 2 * h + 1;
	std::vector<std::vector<float>> k(3, std::vector<float>(n));

	double s2 = (double)scale * scale;
	double sum_g = 0;									// divide by this, so the samples sum to 1 at any scale
	for (int x = -h; x <= h; x++)
		sum_g += exp(-x * x / (2 * s2));

	double sum = 0;
	for (int x = -h; x <= h; x++) {
		double g = exp(-x * x / (2 * s2)) / sum_g;
		k[0][x + h] = (float)g;
		k[1][x + h] = (float)(g * x / s2);
		k[2][x + h] = (float)(g * (x * x - s2) / (s2 * s2));
		sum += k[2][x + h];
	}

	// make the second derivative sum to 0, then the xx, yy and zz kernels do too
	for (float& v : k[2])
		v -= (float)(sum / n);
	return k;
}

// convolve in with a 1D kernel along one axis (0 = x, 1 = y, 2 = z), out has the same size
static void convolve_axis(const float* in, float* out, int X, int Y, int Z,
	const std::vector<float>& kernel, int axis, Border border) {
	int h = (int)kernel.size() / 2;
	std::fill(out, out + (size_t)X * Y * Z, 0.0f);
	for (int z = 0; z < Z; z++)
		for (int y = 0; y < Y; y++) {
			float* o = out + ((size_t)z * Y + y) * X;
			for (int i = -h; i <= h; i++) {
				float w = kernel[i + h];
				int yi = (axis == 1) ? border_index(y + i, Y, border) : y;
				int zi = (axis == 2) ? border_index(z + i, Z, border) : z;
				const float* r = in + ((size_t)zi * Y + yi) * X;
				if (axis == 0) {
					int lo = std::clamp(-i, 0, X), hi = std::clamp(X - i, lo, X);	// x + i is inside for lo <= x < hi
					for (int x = 0; x < lo; x++)
						o[x] += w * r[border_index(x + i, X, border)];
					for (int x = lo; x < hi; x++)
						o[x] += w * r[x + i];
					for (int x = hi; x < X; x++)
						o[x] += w * r[border_index(x + i, X, border)];
				}
				else
					for (int x = 0; x < X; x++)
						o[x] += w * r[x];
			}
		}
}

// Hessian on the CPU, D holds 6 volumes, tmp holds 2
static void hessian3_cpu(const float* src, float* D, float* tmp, int X, int Y, int Z, float scale, Border border) {
	size_t N = (size_t)X * Y * Z;
	std::vector<std::vector<float>> k = make_kernels1(scale);
	float* Dx = tmp;
	float* Dxy = tmp + N;
	for (int ox = 0; ox < 3; ox++) {					// the x pass is shared between components
		convolve_axis(src, Dx, X, Y, Z, k[ox], 0, border);
		for (int i = 0; i < 6; i++) {
			if (H_ORDER[i][0] != ox) continue;
			convolve_axis(Dx, Dxy, X, Y, Z, k[H_ORDER[i][1]], 1, border);
			convolve_axis(Dxy, D + i * N, X, Y, Z, k[H_ORDER[i][2]], 2, border);
		}
	}
}

static void check_size(int X, int Y, int Z) {
	if (X < 1 || Y < 1 || Z < 1)
		throw std::invalid_argument("the volume is empty");
}

static void check_scale(float scale) {
	if (!(scale > 0 && scale <= 10000))
		throw std::invalid_argument("scales must be above 0 and at most 10000, got " + std::to_string(scale));
}

// 2 * v^2, with 0 replaced by a tiny positive value
static float two_squared(float v, const char* name) {
	if (!(v >= 0))
		throw std::invalid_argument(std::string(name) + " must be 0 or larger, got " + std::to_string(v));
	return std::max(2 * v * v, FLT_MIN);
}

void hessian3_array(const float* src, float* D, int X, int Y, int Z, float scale, Border border, bool use_gpu) {
	check_size(X, Y, Z);
	check_scale(scale);
	if (use_gpu)
		return hessian3_gpu(src, D, X, Y, Z, scale, border);
	std::vector<float> tmp(2 * ((size_t)X * Y * Z));
	hessian3_cpu(src, D, tmp.data(), X, Y, Z, scale, border);
}

void frangi3_array(const float* src, float* out, int X, int Y, int Z, const std::vector<float>& scales,
	float A, float B, float C, Border border, bool bright, bool use_gpu) {
	check_size(X, Y, Z);
	if (scales.empty())
		throw std::invalid_argument("the list of scales is empty");
	for (float scale : scales)
		check_scale(scale);
	float alpha = two_squared(A, "alpha"), beta = two_squared(B, "beta"), c = two_squared(C, "c");

	if (use_gpu)
		return frangi3_gpu(src, out, X, Y, Z, scales, alpha, beta, c, border, bright);

	size_t N = (size_t)X * Y * Z;
	std::vector<float> D(6 * N), tmp(2 * N), best(N, 0.0f);
	for (float scale : scales) {
		hessian3_cpu(src, D.data(), tmp.data(), X, Y, Z, scale, border);
		for (size_t i = 0; i < N; i++)
			best[i] = std::max(best[i], vesselness3_at(D.data(), N, i, scale, alpha, beta, c, bright));
	}
	std::copy(best.begin(), best.end(), out);
}
