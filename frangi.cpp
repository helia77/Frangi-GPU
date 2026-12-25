#define _USE_MATH_DEFINES
#include<iostream>
#include<cstdlib>
#include<vector>
#include<algorithm>
#include<sstream>
#include<stdexcept>
#include"tira/image.h"
#include"tira/volume.h"
#include"frangi3.h"
#include<tira/image/colormap.h>

const bool DEBUG = false;
using namespace std;

tira::image<float> convolution_gpu(tira::image<float>& src, float* kernel, int k_size);

//construct Hessian kernels to later convolve with the image
void make_HKernels(float* kern_xx_f, float* kern_xy_f, float* kern_yy_f, float scale) {
	int half_kernel = kernel_half(scale);
	int n_kern_x = 2 * half_kernel + 1;
	int n_kern_y = n_kern_x;

	// kernels are stored row major: index [i * n + j] is row i (image y), column j (image x),
	// the same order the GPU and CPU convolutions read them
	int i = 0, j = 0;
	float s2 = scale * scale;
	double sum_g = 0;						// sum of the 1D Gaussian, its square makes the 2D samples sum to 1
	for (int x = -half_kernel; x <= half_kernel; x++)
		sum_g += exp(-x * x / (2.0 * s2));
	float norm = (float)(1.0 / (sum_g * sum_g * s2 * s2));
	float y2{};
	for (int y = -half_kernel; y <= half_kernel; y++) {
		j = 0;
		y2 = y * y;
		for (int x = -half_kernel; x <= half_kernel; x++) {
			float x2 = x * x;
			kern_yy_f[i * n_kern_x + j] = norm * (y2 - s2) * exp(-(x2 + y2) / (2.0f * s2));
			kern_xy_f[i * n_kern_x + j] = norm * (x * y) * exp(-(x2 + y2) / (2.0f * s2));
			j++;
		}
		i++;
	}

	// the cut Gaussian makes the second derivative kernel sum to a small nonzero value,
	// subtract the mean so it sums to 0 (a constant image gives 0)
	int n_kern = n_kern_x * n_kern_y;
	double sum = 0;
	for (int k = 0; k < n_kern; k++)
		sum += kern_yy_f[k];
	float mean = (float)(sum / n_kern);
	for (int k = 0; k < n_kern; k++)
		kern_yy_f[k] -= mean;

	// kern_xx_f is transpose(kern_yy_f)
	for (int r = 0; r < n_kern_y; r++)
		for (int c = 0; c < n_kern_x; c++)
			kern_xx_f[r * n_kern_x + c] = kern_yy_f[c * n_kern_x + r];

}

// Run 2D Hessian filter with parameter sigma on src, return 3 channel image, comprising Dxx, Dxy, Dyy.
// use_gpu selects the GPU or CPU convolution.
tira::image<float> frangi_hessian(tira::image<float> src, float scale, bool use_gpu) {
	
	int half_kernel = kernel_half(scale);
	int n_kern_x = 2 * half_kernel + 1;
	int n_kern_y = n_kern_x;
	float* kern_xx_f = new float[n_kern_x * n_kern_y]();				// kernel for convolving with image to create Dxx matrix
	float* kern_xy_f = new float[n_kern_x * n_kern_y]();				// kernel for convolving with image to create Dxy matrix
	float* kern_yy_f = new float[n_kern_x * n_kern_y]();				// kernel for convolving with image to create Dyy matrix

	make_HKernels(kern_xx_f, kern_xy_f, kern_yy_f, scale);				// make Hessian mtx and store in (xx, xy, yy) matrices

	tira::image<float> padded_img(src.border_replicate(half_kernel));		// padding the image for same size results for each scale

	clock_t start, stop;

	//								 -----------
	//								| Dxx | Dxy |
	//		Hessian					|----- -----|
	//								| Dxy | Dyy |
	//								 -----------

	tira::image<float> Dxx, Dxy, Dyy;

	if (use_gpu) {														// convolving on GPU
		start = clock();
		
		Dxx = convolution_gpu(padded_img, kern_xx_f, n_kern_x);
		Dxy = convolution_gpu(padded_img, kern_xy_f, n_kern_x);
		Dyy = convolution_gpu(padded_img, kern_yy_f, n_kern_x);

		stop = clock();  // time finishes
		std::cout << "Took " << (double)(stop - start) / CLOCKS_PER_SEC << " s to convolve on GPU" << std::endl;
	}
	else {																// convolving on CPU
		start = clock();
		
		// image(T* data, size_t x, size_t y, size_t c = 1)
		Dxx = padded_img.convolve2(tira::image(kern_xx_f, n_kern_x, n_kern_y));
		Dxy = padded_img.convolve2(tira::image(kern_xy_f, n_kern_x, n_kern_y));
		Dyy = padded_img.convolve2(tira::image(kern_yy_f, n_kern_x, n_kern_y));

		stop = clock();  // time finishes
		std::cout << "Took " << (double)(stop - start) / CLOCKS_PER_SEC << " s to convolve on CPU" << std::endl;
	}

	if (DEBUG) {														// check how the Dxx, Dxy, and Dyy looks
		tira::colormap::cpu2image(Dxx.data(), "Dxx.bmp", Dxx.width(), Dxx.height());
		tira::colormap::cpu2image(Dyy.data(), "Dyy.bmp", Dyy.width(), Dyy.height());
		tira::colormap::cpu2image(Dxy.data(), "Dxy.bmp", Dxy.width(), Dxy.height());
	}

	// save Dxx, Dxy, Dyy as channels in one image and output
	tira::image<float> image_3(Dxx.width(), Dxx.height(), 3);
	//std::cout << src.width() << " ?= " << Dxx.width() << ", " << src.height() << " ?= " << Dxx.height() << std::endl;
	image_3.channel(Dxx.data(), 0);
	image_3.channel(Dxy.data(), 1);
	image_3.channel(Dyy.data(), 2);

	delete[] kern_xx_f;
	delete[] kern_xy_f;
	delete[] kern_yy_f;

	return image_3;
}

// Helper functions - multiplying all image pixels by a float - for tira::image
tira::image<float> mult(tira::image<float> img, float n) {

	tira::image<float> out(img.width(), img.height(), img.channels());

	for (int i = 0; i < img.width(); i++)
		for (int j = 0; j < img.height(); j++)
			for (int c = 0; c < img.channels(); c++)
				out(i, j, c) = img(i, j, c) * n;
	return out;
}


tira::image<float> frangi_eig(tira::image<float> image_3, float beta, float c) {

	tira::image<float> output(image_3.width(), image_3.height());

	for (int x = 0; x < image_3.width(); x++) {
		for (int y = 0; y < image_3.height(); y++) {
			// exctract the hessian matrix equivalent of each pixel
			float dxx = image_3(x, y, 0);
			float dxy = image_3(x, y, 1);
			float dyy = image_3(x, y, 2);

			// calculate eigenvalues from Dxx, Dxy, Dyy
			float tmp = dxx - dyy;
			float tmp2 = sqrt(tmp * tmp + (4 * dxy * dxy));

			// compute eigenvalues
			float mu1 = 0.5 * (dxx + dyy + tmp2);
			float mu2 = 0.5 * (dxx + dyy - tmp2);

			// sort eigenvalues and eigenvectors by absolute value abs(lambda1) < abd(lambda2)
			float lambda1 = (abs(mu1) < abs(mu2)) ? mu1 : mu2;
			float lambda2 = (abs(mu1) < abs(mu2)) ? mu2 : mu1;

			// check if no lambda2 is equal to 0, if yes, given the smallest value possible
			if (lambda2 == 0)
				lambda2 = nextafter(0, 1);

			// Comute the first component of the vesselness equation
			float Rb = lambda1 / lambda2;
			float term1 = exp(-Rb * Rb / beta);
			// Comute the second component of the vesselness equation
			float S2 = (lambda1 * lambda1) + (lambda2 * lambda2);
			float term2 = exp(-S2 / c);

			if (lambda2 < 0)
				output(x,y) = term1 * (1.0f - term2);
			else
				output(x,y) = 0.0f;
		}
	}

	std::cout << "Eigenvalue decomposition done." << std::endl;
	return output;
}

// number of scales in start:step:end, end included. The small tolerance keeps the last scale
// when (end - start) / step is a whole number that float rounding puts just below it.
int num_scales(float start, float end, float step) {
	if (step <= 0 || end < start) {
		std::ostringstream s;
		s << "invalid scale range " << start << ":" << step << ":" << end;
		throw std::invalid_argument(s.str());
	}
	return (int)floor((end - start) / step + 1e-4) + 1;
}

// Apply full Frangi filter to src.Vesselness is saved in J, scale is saved to scale, vessel angle is saved to directions.
tira::image<float> frangi(tira::image<float> src, float B, float C, float start, float end,
	float step, bool use_gpu = true) {

	vector<tira::image<float>> ALLfiltered;
	//vector<float> ALLangles;

	float beta = 2 * B * B;			// based on the formula
	float c = 2 * C * C;			// based on the formula
	int n_scales = num_scales(start, end, step);

	for (int cnt = 1; cnt <= n_scales; cnt++) {
		float scale = start + (cnt - 1) * step;
		std::cout << "\nScale #" << cnt << " (sigma " << scale << ")" << std::endl;
		//create 2D hessians
		tira::image<float> D = frangi_hessian(src, scale, use_gpu);
		
		//correct for scale - D * scale * scale
		D = mult(mult(D, scale), scale);

		// Compute filtered image
		tira::image<float> filtered1 = frangi_eig(D, beta, c);

		//store results
		ALLfiltered.push_back(filtered1);
		std::cout << "Filter number " << std::to_string(cnt) << ": \n\t min: " << filtered1.minv() << "\t max: " << filtered1.maxv() << std::endl;
	}

	tira::image<float> maxVals = ALLfiltered[0];
	float max_v = 0;
	int b = ALLfiltered.size() - 1;

	tira::image<float> output_image(maxVals.width(), maxVals.height());

	//find element-wise maximum across all accumulated filter results
	for (int x = 0; x < maxVals.width(); x++)
		for (int y = 0; y < maxVals.height(); y++) {
			max_v = maxVals(x, y);
			for (int i = 1; i < ALLfiltered.size(); i++)
				if (ALLfiltered[i](x, y) > max_v)
					max_v = ALLfiltered[i](x, y);

			output_image(x, y) = max_v;
		}
	
	//return mult(output_image, 255);
	return output_image;
}


// ---------------------------------------- 3D ---------------------------------------- //
// The filter itself is in frangi3.cpp and frangi3.cu, these functions wrap it for tira::volume.

// 3D Hessian of src at one scale, returns 6 volumes the size of src (xx, xy, xz, yy, yz, zz)
std::vector<tira::volume<float>> frangi_hessian3(tira::volume<float>& src, float scale, bool use_gpu) {
	size_t N = src.size();
	std::vector<float> D(6 * N);
	hessian3_array(src.data(), D.data(), src.X(), src.Y(), src.Z(), scale, Border::nearest, use_gpu);

	std::vector<tira::volume<float>> out(6, tira::volume<float>(src.X(), src.Y(), src.Z()));
	for (int i = 0; i < 6; i++)
		std::copy(D.data() + i * N, D.data() + (i + 1) * N, out[i].data());
	return out;
}

// 3D Frangi filter, max vesselness over a list of scales. See frangi3.h for the options.
tira::volume<float> frangi3(tira::volume<float> src, float A, float B, float C, const std::vector<float>& scales,
	bool use_gpu = true, Border border = Border::nearest, bool bright = true) {

	clock_t t0 = clock();
	tira::volume<float> output(src.X(), src.Y(), src.Z());
	frangi3_array(src.data(), output.data(), src.X(), src.Y(), src.Z(), scales, A, B, C, border, bright, use_gpu);
	std::cout << "Took " << (double)(clock() - t0) / CLOCKS_PER_SEC << " s for " << scales.size()
		<< " scales on " << (use_gpu ? "GPU" : "CPU") << std::endl;
	return output;
}

// the same with the scales start:step:end (end included)
tira::volume<float> frangi3(tira::volume<float> src, float A, float B, float C, float start, float end,
	float step, bool use_gpu = true) {

	std::vector<float> scales(num_scales(start, end, step));
	for (size_t i = 0; i < scales.size(); i++)
		scales[i] = start + i * step;
	return frangi3(src, A, B, C, scales, use_gpu);
}


// FRANGI_NO_MAIN leaves out main so the test can link this file
#ifndef FRANGI_NO_MAIN
// usage: tirafrangi [--cpu | --gpu], GPU is the default
int main(int argc, char** argv) {

    float beta = 1, c = 20, step = 0.5, start = 1, end = 3;
	bool use_gpu = true;
	for (int i = 1; i < argc; i++) {
		std::string arg = argv[i];
		if (arg == "--cpu")
			use_gpu = false;
		else if (arg == "--gpu")
			use_gpu = true;
		else {
			std::cerr << "usage: " << argv[0] << " [--cpu | --gpu]" << std::endl;
			return 1;
		}
	}

    tira::image<float> loaded_image("brain.bmp");
	tira::image<float> img = loaded_image.channel(0);
	tira::image<float> output_img = frangi(img, beta, c, start, end, step, use_gpu);
	tira::colormap::cpu2image(output_img.data(), "result.bmp", output_img.width(), output_img.height(),
		tira::colormap::cmGrayscale);
	return 0;
}
#endif
