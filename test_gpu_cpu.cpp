// Runs the Frangi filter on the CPU and on the GPU with the same input and compares the results.
// Prints the max and mean absolute difference for each scale and for the final (max over scales) result.
// Fails if any max difference is above TOL.
//
// usage: test_gpu_cpu [image.bmp]   (default brain.bmp, skipped if the file is missing)
// The synthetic image (one bright line, one bright blob) always runs.
// 3D: the same comparison on a synthetic 48 x 40 x 32 volume, for the vesselness and the 6 Hessian components.

#include<iostream>
#include<fstream>
#include<sstream>
#include<string>
#include<cmath>
#include<vector>
#include"tira/image.h"
#include"tira/volume.h"

tira::image<float> frangi(tira::image<float> src, float B, float C, float start, float end,
	float step, bool use_gpu);
int num_scales(float start, float end, float step);
std::vector<tira::volume<float>> frangi_hessian3(tira::volume<float>& src, float scale, bool use_gpu);
tira::volume<float> frangi3(tira::volume<float> src, float A, float B, float C, float start, float end,
	float step, bool use_gpu);

const float TOL = 1e-5f;							// vesselness is in [0, 1], measured max difference 5.4e-7
const float TOL3 = 1e-5f;							// 3D vesselness, measured max difference 4.2e-7
const float TOL_H3 = 1e-4f;							// 3D Hessian, measured 1.1e-5 (largest value 32)
const float A3 = 0.5, B3 = 0.5;						// 3D alpha and beta, C and the scales are shared
const float B = 1, C = 20, START = 1, END = 3, STEP = 0.5;

// 128 x 128 image: a vertical line with a Gaussian profile (sigma 2) and a Gaussian blob (sigma 4)
tira::image<float> synthetic() {
	tira::image<float> img(128, 128);
	for (int y = 0; y < 128; y++)
		for (int x = 0; x < 128; x++) {
			float dl = x - 40.0f;
			float bx = x - 90.0f, by = y - 64.0f;
			img(x, y) = 200.0f * exp(-dl * dl / (2 * 2.0f * 2.0f))
				+ 200.0f * exp(-(bx * bx + by * by) / (2 * 4.0f * 4.0f));
		}
	return img;
}

// run the filter with its log output switched off
tira::image<float> run(tira::image<float>& img, float start, float end, bool use_gpu) {
	std::ostringstream sink;
	std::streambuf* old = std::cout.rdbuf(sink.rdbuf());
	tira::image<float> out = frangi(img, B, C, start, end, STEP, use_gpu);
	std::cout.rdbuf(old);
	return out;
}

// print max and mean absolute difference, return false if max > tol
bool compare(const std::string& name, const float* cpu, const float* gpu, size_t n, float tol) {
	double max_d = 0, sum_d = 0, max_v = 0;
	for (size_t i = 0; i < n; i++) {
		double d = std::abs((double)cpu[i] - (double)gpu[i]);
		sum_d += d;
		if (!(d <= max_d)) max_d = d;				// also catches NaN
		if (std::abs(cpu[i]) > max_v) max_v = std::abs(cpu[i]);
	}
	bool ok = max_d <= tol;
	std::cout << "  " << name << "\tmax " << max_d << "\tmean " << sum_d / n
		<< "\t(largest value " << max_v << ")" << (ok ? "" : "\tFAIL") << std::endl;
	return ok;
}

bool test_image(const std::string& name, tira::image<float>& img) {
	std::cout << name << " (" << img.width() << " x " << img.height() << ")" << std::endl;
	bool ok = true;
	int n = num_scales(START, END, STEP);
	for (int i = 0; i < n; i++) {
		float s = START + i * STEP;
		tira::image<float> cpu = run(img, s, s, false);
		tira::image<float> gpu = run(img, s, s, true);
		ok = compare("sigma " + std::to_string(s).substr(0, 4), cpu.data(), gpu.data(), img.width() * img.height(), TOL) && ok;
	}
	tira::image<float> cpu = run(img, START, END, false);
	tira::image<float> gpu = run(img, START, END, true);
	ok = compare("final", cpu.data(), gpu.data(), img.width() * img.height(), TOL) && ok;
	return ok;
}

// 48 x 40 x 32 volume: a tube along x (sigma 2), a tube along (1, 2, 3) (sigma 1.5) and a blob (sigma 3)
tira::volume<float> synthetic3() {
	tira::volume<float> vol(48, 40, 32);
	for (int z = 0; z < 32; z++)
		for (int y = 0; y < 40; y++)
			for (int x = 0; x < 48; x++) {
				float r1 = (y - 10.0f) * (y - 10.0f) + (z - 9.0f) * (z - 9.0f);
				float px = x - 24.0f, py = y - 20.0f, pz = z - 16.0f;
				float t = (px + 2 * py + 3 * pz) / sqrt(14.0f);
				float r2 = px * px + py * py + pz * pz - t * t;
				float bx = x - 38.0f, by = y - 28.0f, bz = z - 20.0f;
				vol(x, y, z) = 200.0f * exp(-r1 / (2 * 2.0f * 2.0f))
					+ 150.0f * exp(-r2 / (2 * 1.5f * 1.5f))
					+ 200.0f * exp(-(bx * bx + by * by + bz * bz) / (2 * 3.0f * 3.0f));
			}
	return vol;
}

tira::volume<float> run3(tira::volume<float>& vol, float start, float end, bool use_gpu) {
	std::ostringstream sink;
	std::streambuf* old = std::cout.rdbuf(sink.rdbuf());
	tira::volume<float> out = frangi3(vol, A3, B3, C, start, end, STEP, use_gpu);
	std::cout.rdbuf(old);
	return out;
}

bool test_volume(const std::string& name, tira::volume<float>& vol) {
	std::cout << name << " (" << vol.X() << " x " << vol.Y() << " x " << vol.Z() << ")" << std::endl;
	const char* parts[6] = { "Dxx", "Dxy", "Dxz", "Dyy", "Dyz", "Dzz" };
	bool ok = true;
	int n = num_scales(START, END, STEP);
	for (int i = 0; i < n; i++) {
		float s = START + i * STEP;
		std::string label = "sigma " + std::to_string(s).substr(0, 4);
		std::vector<tira::volume<float>> Dc = frangi_hessian3(vol, s, false);
		std::vector<tira::volume<float>> Dg = frangi_hessian3(vol, s, true);
		for (int j = 0; j < 6; j++)
			ok = compare(label + " " + parts[j], Dc[j].data(), Dg[j].data(), vol.size(), TOL_H3) && ok;
		tira::volume<float> cpu = run3(vol, s, s, false);
		tira::volume<float> gpu = run3(vol, s, s, true);
		ok = compare(label, cpu.data(), gpu.data(), vol.size(), TOL3) && ok;
	}
	tira::volume<float> cpu = run3(vol, START, END, false);
	tira::volume<float> gpu = run3(vol, START, END, true);
	ok = compare("final", cpu.data(), gpu.data(), vol.size(), TOL3) && ok;
	return ok;
}

int main(int argc, char** argv) {
	std::string filename = (argc > 1) ? argv[1] : "brain.bmp";
	std::cout << "tolerance 2D " << TOL << ", 3D " << TOL3 << ", 3D Hessian " << TOL_H3 << ", B " << B << ", C " << C
		<< ", scales " << START << ":" << STEP << ":" << END << std::endl;

	bool ok = true;
	tira::image<float> syn = synthetic();
	ok = test_image("synthetic", syn) && ok;

	tira::volume<float> syn3 = synthetic3();
	ok = test_volume("synthetic 3D", syn3) && ok;

	if (std::ifstream(filename).good()) {
		tira::image<float> loaded(filename);
		tira::image<float> img = loaded.channel(0);
		ok = test_image(filename, img) && ok;
	}
	else
		std::cout << filename << " not found, skipped" << std::endl;

	std::cout << (ok ? "PASS" : "FAIL") << std::endl;
	return ok ? 0 : 1;
}
