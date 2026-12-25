// 3D Frangi filter on plain float arrays, without TIRA.
// Volumes are stored x fastest: voxel (x, y, z) is at (z * Y + y) * X + x.
#pragma once
#include<cmath>
#include<new>
#include<string>
#include<vector>

#ifdef __CUDACC__
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif

// values outside the volume: nearest repeats the edge voxel (a a a | a b c d | d d d),
// reflect mirrors the volume (c b a | a b c d | d c b), the same as in scipy.ndimage
enum class Border { nearest, reflect };

// thrown when the volume does not fit in GPU memory
struct GpuMemoryError : std::bad_alloc {
	std::string message;
	GpuMemoryError(const std::string& m) : message(m) {}
	const char* what() const noexcept override { return message.c_str(); }
};

// Max vesselness of src over the scales, written to out (X * Y * Z values).
// A, B and C are alpha, beta and c of the filter, 0 is replaced by a tiny positive value.
// bright = true finds bright vessels on a dark background, false finds dark vessels.
// Throws std::invalid_argument, GpuMemoryError, or std::runtime_error for other CUDA errors.
void frangi3_array(const float* src, float* out, int X, int Y, int Z, const std::vector<float>& scales,
	float A, float B, float C, Border border = Border::nearest, bool bright = true, bool use_gpu = true);

// Hessian of src at one scale, written to D as 6 volumes (xx, xy, xz, yy, yz, zz)
void hessian3_array(const float* src, float* D, int X, int Y, int Z, float scale,
	Border border = Border::nearest, bool use_gpu = true);

// true if CUDA finds a GPU, never throws
bool gpu_available();


// ---------------------------- shared by frangi3.cpp and frangi3.cu ---------------------------- //

// Hessian components in the order they are stored
enum { H_XX, H_XY, H_XZ, H_YY, H_YZ, H_ZZ };

// derivative order along x, y and z for each component
const int H_ORDER[6][3] = { {2, 0, 0}, {1, 1, 0}, {1, 0, 1}, {0, 2, 0}, {0, 1, 1}, {0, 0, 2} };

// frangi3.cpp
int kernel_half(float scale);
std::vector<std::vector<float>> make_kernels1(float scale);

// frangi3.cu, alpha = 2A^2, beta = 2B^2, c = 2C^2
void frangi3_gpu(const float* src, float* out, int X, int Y, int Z, const std::vector<float>& scales,
	float alpha, float beta, float c, Border border, bool bright);
void hessian3_gpu(const float* src, float* D, int X, int Y, int Z, float scale, Border border);

// index of the voxel used for position p on a line of n voxels, p can be any distance outside
HOST_DEVICE inline int border_index(int p, int n, Border border) {
	if (p >= 0 && p < n) return p;
	if (border == Border::nearest) return p < 0 ? 0 : n - 1;
	p %= 2 * n;
	if (p < 0) p += 2 * n;
	return p < n ? p : 2 * n - 1 - p;
}

// eigenvalues of the symmetric matrix [a b c; b d e; c e f], closed form
HOST_DEVICE inline void eig3_symmetric(double a, double b, double c, double d, double e, double f, double l[3]) {
	double p1 = b * b + c * c + e * e;
	if (p1 == 0) {
		l[0] = a; l[1] = d; l[2] = f;
		return;
	}
	double q = (a + d + f) / 3;
	double p = sqrt(((a - q) * (a - q) + (d - q) * (d - q) + (f - q) * (f - q) + 2 * p1) / 6);
	// B = (A - q I) / p, r = det(B) / 2
	double ba = (a - q) / p, bd = (d - q) / p, bf = (f - q) / p;
	double bb = b / p, bc = c / p, be = e / p;
	double r = (ba * (bd * bf - be * be) - bb * (bb * bf - be * bc) + bc * (bb * be - bd * bc)) / 2;
	r = r < -1 ? -1 : (r > 1 ? 1 : r);
	double phi = acos(r) / 3;
	const double third_turn = 2.09439510239319549231;			// 2 pi / 3
	l[0] = q + 2 * p * cos(phi);
	l[2] = q + 2 * p * cos(phi + third_turn);
	l[1] = 3 * q - l[0] - l[2];
}

// eigenvalues of H (6 components) sorted by absolute value, |l[0]| <= |l[1]| <= |l[2]|
HOST_DEVICE inline void sorted_eig3(const float H[6], double l[3]) {
	eig3_symmetric(H[H_XX], H[H_XY], H[H_XZ], H[H_YY], H[H_YZ], H[H_ZZ], l);
	for (int i : { 0, 1, 0 })
		if (fabs(l[i + 1]) < fabs(l[i])) {
			double t = l[i];
			l[i] = l[i + 1];
			l[i + 1] = t;
		}
}

// 3D vesselness of one voxel, alpha = 2A^2, beta = 2B^2, c = 2C^2
HOST_DEVICE inline float vesselness3(const float H[6], float alpha, float beta, float c) {
	double l[3];
	sorted_eig3(H, l);

	// bright vessels need lambda2 < 0 and lambda3 < 0
	if (l[1] >= 0 || l[2] >= 0)
		return 0.0f;
	double Ra = l[1] / l[2];									// plate vs line
	double Rb = fabs(l[0]) / sqrt(l[1] * l[2]);					// blob vs line
	double S2 = l[0] * l[0] + l[1] * l[1] + l[2] * l[2];
	return (float)((1.0 - exp(-Ra * Ra / alpha)) * exp(-Rb * Rb / beta) * (1.0 - exp(-S2 / c)));
}

// vesselness of voxel i from the 6 Hessian volumes in D (N voxels each) at one scale
HOST_DEVICE inline float vesselness3_at(const float* D, size_t N, size_t i, float scale,
	float alpha, float beta, float c, bool bright) {
	float H[6];
	for (int j = 0; j < 6; j++) {
		H[j] = D[j * N + i] * scale * scale;			// correct for scale
		if (!bright) H[j] = -H[j];						// dark vessels are bright in the negative
	}
	return vesselness3(H, alpha, beta, c);
}
