// Runs the Frangi filter on the CPU and on the GPU with the same input and compares the results.
// Prints the max and mean absolute difference for each scale and for the final (max over scales) result.
// Fails if any max difference is above TOL.
//
// usage: test_gpu_cpu [image.bmp]   (default brain.bmp, skipped if the file is missing)
// The synthetic image (one bright line, one bright blob) always runs.
// 3D: the same comparison on a synthetic 48 x 40 x 32 volume, for the vesselness and the 6 Hessian components,
// then with a reflected border, dark vessels, a list of scales and a volume smaller than the kernels.
// The kernels: the Gaussian sums to 1, the second derivatives sum to 0.

#include<iostream>
#include<fstream>
#include<sstream>
#include<string>
#include<cmath>
#include<vector>
#include<stdexcept>
#include"tira/image.h"
#include"tira/volume.h"
#include"frangi3.h"

tira::image<float> frangi(tira::image<float> src, float B, float C, float start, float end,
	float step, bool use_gpu);
int num_scales(float start, float end, float step);
void make_HKernels(float* kern_xx_f, float* kern_xy_f, float* kern_yy_f, float scale);
std::vector<tira::volume<float>> frangi_hessian3(tira::volume<float>& src, float scale, bool use_gpu);
tira::volume<float> frangi3(tira::volume<float> src, float A, float B, float C, float start, float end,
	float step, bool use_gpu);

const float TOL = 1e-5f;							// vesselness is in [0, 1], measured max difference 5.4e-7
const float TOL3 = 1e-5f;							// 3D vesselness, measured max difference 3.3e-7
const float TOL_H3 = 1e-4f;							// 3D Hessian, measured 1.5e-5 (largest value 32)
const double TOL_K = 1e-6;							// kernel sums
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

// CPU vs GPU for every border and vessel color, scales given as a list
bool test_options(const std::string& name, tira::volume<float>& vol, const std::vector<float>& scales) {
	int X = vol.X(), Y = vol.Y(), Z = vol.Z();
	size_t N = vol.size();
	std::cout << name << " (" << X << " x " << Y << " x " << Z << "), scales";
	for (float s : scales) std::cout << " " << s;
	std::cout << std::endl;

	bool ok = true;
	std::vector<float> cpu(6 * N), gpu(6 * N);
	for (Border border : { Border::nearest, Border::reflect }) {
		std::string label = (border == Border::nearest) ? "nearest" : "reflect";
		for (float s : scales) {
			hessian3_array(vol.data(), cpu.data(), X, Y, Z, s, border, false);
			hessian3_array(vol.data(), gpu.data(), X, Y, Z, s, border, true);
			ok = compare(label + " Hessian " + std::to_string(s).substr(0, 4), cpu.data(), gpu.data(), 6 * N, TOL_H3) && ok;
		}
		for (bool bright : { true, false }) {
			frangi3_array(vol.data(), cpu.data(), X, Y, Z, scales, A3, B3, C, border, bright, false);
			frangi3_array(vol.data(), gpu.data(), X, Y, Z, scales, A3, B3, C, border, bright, true);
			ok = compare(label + (bright ? " bright" : " dark"), cpu.data(), gpu.data(), N, TOL3) && ok;
		}
	}
	return ok;
}

bool check(const std::string& name, bool ok) {
	std::cout << "  " << name << (ok ? "\tok" : "\tFAIL") << std::endl;
	return ok;
}

// the sampled Gaussian must sum to 1 and the second derivative kernels to 0, also at small scales
bool test_kernels() {
	std::cout << "kernels" << std::endl;
	bool ok = true;
	for (float s : { 0.3f, 0.5f, 1.0f, 1.7f, 2.0f, 3.0f }) {
		std::string label = "sigma " + std::to_string(s).substr(0, 4);
		int h = kernel_half(s), n = 2 * h + 1;

		// 1D kernels of the 3D filter
		std::vector<std::vector<float>> k = make_kernels1(s);
		double sum0 = 0, sum2 = 0;
		for (int i = 0; i < n; i++) {
			sum0 += k[0][i];
			sum2 += k[2][i];
		}

		// 2D kernels: sum(kern_xy * x * y) is (m / s^2)^2 times the sum of the 2D Gaussian,
		// where m is the variance of the samples
		std::vector<float> xx(n * n), xy(n * n), yy(n * n);
		make_HKernels(xx.data(), xy.data(), yy.data(), s);
		double g_sum = 0, m = 0, sum_xx = 0, sum_yy = 0, sum_xy = 0;
		for (int y = -h; y <= h; y++) {
			double g = exp(-y * y / (2.0 * s * s));
			g_sum += g;
			m += g * y * y;
			for (int x = -h; x <= h; x++) {
				int i = (y + h) * n + x + h;
				sum_xx += xx[i];
				sum_yy += yy[i];
				sum_xy += (double)xy[i] * x * y;
			}
		}
		m /= g_sum * s * s;
		double sum_2d = sum_xy / (m * m);

		std::cout << "  " << label << "\tGaussian sum - 1: 1D " << sum0 - 1 << ", 2D " << sum_2d - 1
			<< "\tsecond derivative sum: 1D " << sum2 << ", 2D " << sum_xx << " " << sum_yy << std::endl;
		ok = check(label + " Gaussian 1D", std::abs(sum0 - 1) < TOL_K) && ok;
		ok = check(label + " Gaussian 2D", std::abs(sum_2d - 1) < TOL_K) && ok;
		ok = check(label + " second derivative", std::abs(sum2) < TOL_K && std::abs(sum_xx) < TOL_K && std::abs(sum_yy) < TOL_K) && ok;
	}
	return ok;
}

template<class E, class F> bool throws(F f) {
	try { f(); }
	catch (const E&) { return true; }
	catch (...) {}
	return false;
}

// things the CPU vs GPU comparison cannot see, because both paths share the code
bool test_rules(tira::volume<float>& vol) {
	std::cout << "border, dark vessels and errors" << std::endl;
	int X = vol.X(), Y = vol.Y(), Z = vol.Z();
	size_t N = vol.size();

	// positions -9 .. 12 on the line a b c d
	std::string nearest, reflect;
	for (int p = -9; p <= 12; p++) {
		nearest += "abcd"[border_index(p, 4, Border::nearest)];
		reflect += "abcd"[border_index(p, 4, Border::reflect)];
	}
	bool ok = check("nearest", nearest == "aaaaaaaaaabcdddddddddd");
	ok = check("reflect", reflect == "aabcddcbaabcddcbaabcdd") && ok;

	std::vector<float> negative(N), a(N), b(N);
	for (size_t i = 0; i < N; i++)
		negative[i] = -vol.data()[i];
	const std::vector<float> scales = { 1, 2 };
	for (bool gpu : { false, true }) {
		frangi3_array(vol.data(), a.data(), X, Y, Z, scales, A3, B3, C, Border::nearest, true, gpu);
		frangi3_array(negative.data(), b.data(), X, Y, Z, scales, A3, B3, C, Border::nearest, false, gpu);
		ok = check(std::string("dark = bright of the negative, ") + (gpu ? "GPU" : "CPU"), a == b) && ok;
	}

	auto filter = [&](const std::vector<float>& s, float alpha, int n) {
		frangi3_array(vol.data(), a.data(), n, n, n, s, alpha, B3, C);
	};
	ok = check("no scales", throws<std::invalid_argument>([&] { filter({}, A3, 8); })) && ok;
	ok = check("scale 0", throws<std::invalid_argument>([&] { filter({ 1, 0 }, A3, 8); })) && ok;
	ok = check("negative alpha", throws<std::invalid_argument>([&] { filter({ 1 }, -1, 8); })) && ok;
	ok = check("empty volume", throws<std::invalid_argument>([&] { filter({ 1 }, A3, 0); })) && ok;
	// 4000^3 needs 2.3 TB, this stops before the volume is read
	ok = check("too big for the GPU", throws<GpuMemoryError>([&] { filter({ 1 }, A3, 4000); })) && ok;
	filter({ 1 }, A3, 8);
	ok = check("works after an error", true) && ok;
	return ok;
}

int main(int argc, char** argv) {
	std::string filename = (argc > 1) ? argv[1] : "brain.bmp";
	std::cout << "tolerance 2D " << TOL << ", 3D " << TOL3 << ", 3D Hessian " << TOL_H3 << ", B " << B << ", C " << C
		<< ", scales " << START << ":" << STEP << ":" << END << std::endl;

	bool ok = test_kernels();
	tira::image<float> syn = synthetic();
	ok = test_image("synthetic", syn) && ok;

	tira::volume<float> syn3 = synthetic3();
	ok = test_volume("synthetic 3D", syn3) && ok;
	ok = test_options("3D options", syn3, { 1, 1.7f, 3 }) && ok;
	tira::volume<float> small(9, 7, 5);					// the kernels reach 4 to 12 voxels to each side
	for (int z = 0; z < 5; z++)
		for (int y = 0; y < 7; y++)
			for (int x = 0; x < 9; x++)
				small(x, y, z) = syn3(x + 20, y + 16, z + 14);
	ok = test_options("3D smaller than the kernels", small, { 1, 2, 3 }) && ok;
	ok = test_rules(syn3) && ok;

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
