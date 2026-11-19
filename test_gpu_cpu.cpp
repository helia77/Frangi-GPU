// Runs the Frangi filter on the CPU and on the GPU with the same input and compares the results.
// Prints the max and mean absolute difference for each scale and for the final (max over scales) result.
// Fails if any max difference is above TOL.
//
// usage: test_gpu_cpu [image.bmp]   (default brain.bmp, skipped if the file is missing)
// The synthetic image (one bright line, one bright blob) always runs.

#include<iostream>
#include<fstream>
#include<sstream>
#include<string>
#include<cmath>
#include"tira/image.h"

tira::image<float> frangi(tira::image<float> src, float B, float C, float start, float end,
	float step, bool use_gpu);
int num_scales(float start, float end, float step);

const float TOL = 1e-5f;							// vesselness is in [0, 1], measured max difference 5.4e-7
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

// print max and mean absolute difference, return false if max > TOL
bool compare(const std::string& name, tira::image<float>& cpu, tira::image<float>& gpu) {
	double max_d = 0, sum_d = 0;
	size_t n = cpu.width() * cpu.height();
	for (size_t y = 0; y < cpu.height(); y++)
		for (size_t x = 0; x < cpu.width(); x++) {
			double d = std::abs((double)cpu(x, y) - (double)gpu(x, y));
			sum_d += d;
			if (d > max_d) max_d = d;
		}
	bool ok = max_d <= TOL;
	std::cout << "  " << name << "\tmax " << max_d << "\tmean " << sum_d / n
		<< "\t(vesselness max " << cpu.maxv() << ")" << (ok ? "" : "\tFAIL") << std::endl;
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
		ok = compare("sigma " + std::to_string(s).substr(0, 4), cpu, gpu) && ok;
	}
	tira::image<float> cpu = run(img, START, END, false);
	tira::image<float> gpu = run(img, START, END, true);
	ok = compare("final", cpu, gpu) && ok;
	return ok;
}

int main(int argc, char** argv) {
	std::string filename = (argc > 1) ? argv[1] : "brain.bmp";
	std::cout << "tolerance " << TOL << ", B " << B << ", C " << C
		<< ", scales " << START << ":" << STEP << ":" << END << std::endl;

	bool ok = true;
	tira::image<float> syn = synthetic();
	ok = test_image("synthetic", syn) && ok;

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
