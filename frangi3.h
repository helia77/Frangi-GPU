// 3D code shared by the CPU path (frangi.cpp) and the GPU path (gpu.cu)
#pragma once
#include<cmath>
#include<vector>
#include"tira/volume.h"

#ifdef __CUDACC__
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif

// Hessian components in the order they are stored
enum { H_XX, H_XY, H_XZ, H_YY, H_YZ, H_ZZ };

// derivative order along x, y and z for each component
const int H_ORDER[6][3] = { {2, 0, 0}, {1, 1, 0}, {1, 0, 1}, {0, 2, 0}, {0, 1, 1}, {0, 0, 2} };

// frangi.cpp
std::vector<std::vector<float>> make_kernels1(float scale);

// gpu.cu
std::vector<tira::volume<float>> hessian3_gpu(tira::volume<float>& src, float scale);
tira::volume<float> frangi3_gpu(tira::volume<float>& src, float alpha, float beta, float c, const std::vector<float>& scales);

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
