#define _USE_MATH_DEFINES
#include<iostream>
#include<cstdlib>
#include<vector>
#include<algorithm>
#include"tira/image.h"
#include"tira/volume.h"
#include<tira/image/colormap.h>

# define PI 3.14159265358979323846  /* pi */
const bool DEBUG = false;
using namespace std;

tira::image<float> convolution_gpu(tira::image<float>& src, float* kernel, int k_size);

// half width of the Hessian kernels, the Gaussian is cut at 4 sigma
int kernel_half(float scale) {
	return (int)ceil(4 * scale);
}

//construct Hessian kernels to later convolve with the image
void make_HKernels(float* kern_xx_f, float* kern_xy_f, float* kern_yy_f, float scale) {
	int half_kernel = kernel_half(scale);
	int n_kern_x = 2 * half_kernel + 1;
	int n_kern_y = n_kern_x;

	// kernels are stored row major: index [i * n + j] is row i (image y), column j (image x),
	// the same order the GPU and CPU convolutions read them
	int i = 0, j = 0;
	float s2 = scale * scale;
	float s6 = s2 * s2 * s2;
	float half_PI_s6 = 1.0f / (2.0f * (float)PI * s6);
	float y2{};
	for (int y = -half_kernel; y <= half_kernel; y++) {
		j = 0;
		y2 = y * y;
		for (int x = -half_kernel; x <= half_kernel; x++) {
			float x2 = x * x;
			kern_yy_f[i * n_kern_x + j] = half_PI_s6 * (y2 - s2) * exp(-(x2 + y2) / (2.0f * s2));
			kern_xy_f[i * n_kern_x + j] = half_PI_s6 * (x * y) * exp(-(x2 + y2) / (2.0f * s2));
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
		std::cerr << "invalid scale range " << start << ":" << step << ":" << end << std::endl;
		exit(EXIT_FAILURE);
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

// Hessian components in the order used for kernels and filtered volumes
enum { H_XX, H_XY, H_XZ, H_YY, H_YZ, H_ZZ };

// 3D Hessian kernels, n^3 values each with n = 2 * kernel_half(scale) + 1,
// stored x fastest: index [(z * n + y) * n + x]
std::vector<std::vector<float>> make_HKernels3(float scale) {
	int h = kernel_half(scale);
	int n = 2 * h + 1;
	std::vector<std::vector<float>> k(6, std::vector<float>(n * n * n));

	float s2 = scale * scale;
	// second derivatives of the 3D Gaussian: G * (x^2 - s^2) / s^4 and G * x * y / s^4
	float norm = 1.0f / (pow(2.0f * (float)PI, 1.5f) * s2 * s2 * s2 * scale);
	for (int z = -h; z <= h; z++)
		for (int y = -h; y <= h; y++)
			for (int x = -h; x <= h; x++) {
				int i = ((z + h) * n + (y + h)) * n + (x + h);
				float g = norm * exp(-(float)(x * x + y * y + z * z) / (2.0f * s2));
				k[H_XX][i] = g * (x * x - s2);
				k[H_XY][i] = g * (x * y);
				k[H_XZ][i] = g * (x * z);
				k[H_YZ][i] = g * (y * z);
			}

	// make the xx kernel sum to 0, as in 2D
	double sum = 0;
	for (float v : k[H_XX])
		sum += v;
	float mean = (float)(sum / k[H_XX].size());
	for (float& v : k[H_XX])
		v -= mean;

	// yy and zz are the xx kernel with the axes swapped
	for (int z = 0; z < n; z++)
		for (int y = 0; y < n; y++)
			for (int x = 0; x < n; x++) {
				k[H_YY][(z * n + y) * n + x] = k[H_XX][(z * n + x) * n + y];
				k[H_ZZ][(z * n + y) * n + x] = k[H_XX][(x * n + y) * n + z];
			}
	return k;
}

// pad the volume by w voxels on every side, copying the nearest edge voxel
tira::volume<float> pad_replicate3(tira::volume<float>& src, int w) {
	int X = src.X(), Y = src.Y(), Z = src.Z();
	tira::volume<float> out(X + 2 * w, Y + 2 * w, Z + 2 * w);
	for (int z = 0; z < (int)out.Z(); z++)
		for (int y = 0; y < (int)out.Y(); y++)
			for (int x = 0; x < (int)out.X(); x++)
				out(x, y, z) = src(std::clamp(x - w, 0, X - 1), std::clamp(y - w, 0, Y - 1), std::clamp(z - w, 0, Z - 1));
	return out;
}

// valid region convolution on the CPU (kernel not flipped, as in 2D): output is (X - n + 1, Y - n + 1, Z - n + 1)
tira::volume<float> convolution_cpu3(tira::volume<float>& src, const float* kernel, int n) {
	int X = src.X(), Y = src.Y();
	tira::volume<float> out(src.X() - n + 1, src.Y() - n + 1, src.Z() - n + 1);
	const float* in = src.data();
	for (int z = 0; z < (int)out.Z(); z++)
		for (int y = 0; y < (int)out.Y(); y++)
			for (int x = 0; x < (int)out.X(); x++) {
				float conv = 0;
				for (int kz = 0; kz < n; kz++)
					for (int ky = 0; ky < n; ky++)
						for (int kx = 0; kx < n; kx++)
							conv += in[((size_t)(z + kz) * Y + (y + ky)) * X + (x + kx)] * kernel[(kz * n + ky) * n + kx];
				out(x, y, z) = conv;
			}
	return out;
}

// 3D Hessian of src at one scale, returns 6 volumes the size of src (xx, xy, xz, yy, yz, zz)
std::vector<tira::volume<float>> frangi_hessian3(tira::volume<float>& src, float scale) {
	int h = kernel_half(scale);
	int n = 2 * h + 1;
	std::vector<std::vector<float>> kernels = make_HKernels3(scale);
	tira::volume<float> padded = pad_replicate3(src, h);

	clock_t start = clock();
	std::vector<tira::volume<float>> D;
	for (int i = 0; i < 6; i++)
		D.push_back(convolution_cpu3(padded, kernels[i].data(), n));
	clock_t stop = clock();
	std::cout << "Took " << (double)(stop - start) / CLOCKS_PER_SEC << " s to convolve on CPU" << std::endl;
	return D;
}

// eigenvalues of the symmetric matrix [a b c; b d e; c e f], closed form
void eig3_symmetric(double a, double b, double c, double d, double e, double f, double l[3]) {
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
	r = std::clamp(r, -1.0, 1.0);
	double phi = acos(r) / 3;
	l[0] = q + 2 * p * cos(phi);
	l[2] = q + 2 * p * cos(phi + 2 * PI / 3);
	l[1] = 3 * q - l[0] - l[2];
}

// 3D vesselness from the Hessian volumes, alpha = 2A^2, beta = 2B^2, c = 2C^2
tira::volume<float> frangi_eig3(std::vector<tira::volume<float>>& D, float alpha, float beta, float c) {
	tira::volume<float> output(D[0].X(), D[0].Y(), D[0].Z());
	size_t N = output.size();
	float* out = output.data();
	for (size_t i = 0; i < N; i++) {
		double l[3];
		eig3_symmetric(D[H_XX].data()[i], D[H_XY].data()[i], D[H_XZ].data()[i],
			D[H_YY].data()[i], D[H_YZ].data()[i], D[H_ZZ].data()[i], l);

		// sort by absolute value, |lambda1| <= |lambda2| <= |lambda3|
		std::sort(l, l + 3, [](double u, double v) { return std::abs(u) < std::abs(v); });
		double lambda1 = l[0], lambda2 = l[1], lambda3 = l[2];

		// bright vessels need lambda2 < 0 and lambda3 < 0
		if (lambda2 >= 0 || lambda3 >= 0) {
			out[i] = 0.0f;
			continue;
		}
		double Ra = lambda2 / lambda3;									// plate vs line
		double Rb = std::abs(lambda1) / sqrt(lambda2 * lambda3);		// blob vs line
		double S2 = lambda1 * lambda1 + lambda2 * lambda2 + lambda3 * lambda3;
		out[i] = (float)((1.0 - exp(-Ra * Ra / alpha)) * exp(-Rb * Rb / beta) * (1.0 - exp(-S2 / c)));
	}
	return output;
}

// 3D Frangi filter, max vesselness over the scales start:step:end (end included)
tira::volume<float> frangi3(tira::volume<float> src, float A, float B, float C, float start, float end, float step) {

	float alpha = 2 * A * A;
	float beta = 2 * B * B;
	float c = 2 * C * C;
	int n_scales = num_scales(start, end, step);

	tira::volume<float> output(src.X(), src.Y(), src.Z());
	output = 0;
	for (int cnt = 1; cnt <= n_scales; cnt++) {
		float scale = start + (cnt - 1) * step;
		std::cout << "\nScale #" << cnt << " (sigma " << scale << ")" << std::endl;
		std::vector<tira::volume<float>> D = frangi_hessian3(src, scale);

		// correct for scale - D * scale * scale
		for (tira::volume<float>& d : D) {
			float* p = d.data();
			for (size_t i = 0; i < d.size(); i++)
				p[i] = p[i] * scale * scale;
		}

		tira::volume<float> filtered = frangi_eig3(D, alpha, beta, c);
		std::cout << "Filter number " << cnt << ": \n\t min: " << filtered.minv() << "\t max: " << filtered.maxv() << std::endl;

		// element-wise maximum across scales
		float* o = output.data();
		float* f = filtered.data();
		for (size_t i = 0; i < output.size(); i++)
			if (f[i] > o[i])
				o[i] = f[i];
	}
	return output;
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
