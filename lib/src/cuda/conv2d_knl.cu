// #include <stdlib.h>
// #include <stdio.h>
// #include <cuda_runtime.h>
// // #include "../inc/cuda/tools.cuh"
#include "../inc/cuda/conv2d.cuh"
// #include "../inc/tools.h"


/*******************************************************************************
 * @brief 
 * Use convolution kernel only with odd dims for now.
 * Important note: designed for conv kernel with odd width and odd height ATM.
 * Improvement will come later if requested.
 * 
 * 1)The input image MUST be larger/"upscaled" of its padding value.
 * eg. a 8x8 raw image with a padding of 1 should be "inserted" in the center of a 10*10 matrix as input for this function.
 *
 * @param inData Pointer to the input matrixes sequences
 * @param outData Pointer to the output matrixes sequence
 * @param params Pointer to convolution parameters (CuConvParams struct)
 * @return void
*******************************************************************************/
#if 1
__global__ void CONV2D_GLOBALMEM_FLAT(const CuConvParams* params) {

	const int iWidth	= params->deviceInput.shape.width;
	const int iHeight	= params->deviceInput.shape.height;
	const int nChannels	= params->deviceInput.shape.depth;

	const int kWidth	= params->kWidth;
	const int padding	= params->padding;
	const int stride	= params->stride;
	const int nFilter	= params->nOutputsPerChannel;

	const WEIGHT_TYPE*	bias	= params->deviceBiasData; // TODO localize values
	const DATA_TYPE* 	iData	= params->deviceInput.raw_data;
	const WEIGHT_TYPE*	kData	= params->deviceKernelsData;
	DATA_TYPE* 			oData	= params->deviceOutput.raw_data;

	const int oWidth	= params->deviceOutput.shape.width;
	const int oSize		= params->oWidth_X_Height;

	const int sSize = iWidth * iHeight; // input slice size (ie. input image size of one channel)

	const int kSize = kWidth * kWidth; // conv knl slice size
	const int fSize = kSize * nChannels; // conv filter size (all knl slices of one filter)

	int granularity = params->cuBlockGridParams.granularity;

	// printf("iWidth: %i iHeight: %i nChannels: %i \n", iWidth, iHeight, nChannels);
	// printf("sSize: %i iSize: %i \n", sSize, iSize);
	// printf("kSize: %i fSize: %i \n", kSize, fSize);
	for (int g = 0; g < granularity; ++g){
		int p = (threadIdx.x + blockIdx.x * blockDim.x)*granularity + g;
		int ox = p%oWidth;
		int oy = (p%oSize)/oWidth;
		int ix = (ox - padding) * stride;
		int iy = (oy - padding) * stride;

		for (int filterIdx = 0; filterIdx < nFilter; ++filterIdx) {
			WEIGHT_TYPE sum = bias[filterIdx];
			// printf("bias[%i]: %lf\n", filterIdx, bias[filterIdx]);
			for (int chanIdx = 0; chanIdx < nChannels; ++chanIdx){
				for(int ky = 0; ky < kWidth; ++ky) {
					int y = iy + ky;
					for(int kx = 0; kx < kWidth; ++kx) {
						int x = ix + kx;
						// test if in bounds
						int isInBoundaries = (x>=0)&&(x<iWidth)&&(y>=0)&&(y<iHeight);
						int iIdx = isInBoundaries*(y*iWidth + chanIdx*sSize + x+1); // The +1 is for padding value trick
						int kIdx = ky*kWidth + kx + chanIdx*kSize + filterIdx*fSize;
						float iVal = iData[iIdx];
						float kVal = kData[kIdx];
						sum += iVal * kVal;
                        // printf("iData[%i]: %lf \t| kData[%i]: %lf  \t| chanIdx: %i  \t| filterIdx: %i\n"
								// , iIdx, iData[iIdx], kIdx, kData[kIdx], chanIdx, filterIdx);
					}
				}
			}
			int oIdx = ox + oy*oWidth + filterIdx*oSize;
///////////////////////////////////////////////////////////////////////
#if defined(IACLIB_CONV2D_ACTIVATION_RELU)
			oData[oIdx] = sum * (sum>0.f);
#endif
#if defined(IACLIB_CONV2D_ACTIVATION_SIGMOID)
			oData[oIdx] = 1.f / (1.f + exp(-sum));
#endif
#if defined(IACLIB_CONV2D_ACTIVATION_SOFTMAX)
			oData[oIdx] = sum;
			// NOTE: softmax will be done after/outside this kernel for now
#endif
#if defined(IACLIB_CONV2D_ACTIVATION_NONE)
			oData[oIdx] = sum;
#endif
///////////////////////////////////////////////////////////////////////
		}
	}
}
#else
__global__ void CONV2D_GLOBALMEM_FLAT(const CuConvParams* params) {

	const int iWidth	= params->deviceInput.shape.width;
	const int iHeight	= params->deviceInput.shape.height;
	const int nChannels	= params->deviceInput.shape.depth;

	const int kWidth	= params->kWidth;
	const int padding	= params->padding;
	const int nOutputsPerChannel	= params->nOutputsPerChannel;

	const WEIGHT_TYPE*	bias	= params->deviceBiasData; // TODO localize values
	const DATA_TYPE* 	iData	= params->deviceInput.raw_data;
	const WEIGHT_TYPE*	kData	= params->deviceKernelsData;
	DATA_TYPE* 		oData	= params->deviceOutput.raw_data;

	const int oWidth	= params->deviceOutput.shape.width;
	const int oSize		= params->oWidth_X_Height;

	const int iWidth_X_channels = iWidth * nChannels;
	const int kSize = kWidth * kWidth;

	int granularity = params->cuBlockGridParams.granularity;

	for (int g = 0; g < granularity; ++g){
		int p = (threadIdx.x + blockIdx.x * blockDim.x)*granularity + g;
		int ox = p%oWidth;
		int oy = (p%oSize)/oWidth;
		int ix = ox - padding;
		int iy = oy - padding;

		for (int chanIdx = 0; chanIdx < nChannels; ++chanIdx){
			for (int oPerChanIdx = 0; oPerChanIdx < nOutputsPerChannel; ++oPerChanIdx) {
				WEIGHT_TYPE sum = bias[oPerChanIdx];
				for(int ky = 0; ky < kWidth; ++ky) {
					int y = iy + ky;
					for(int kx = 0; kx < kWidth; ++kx) {
						int x = ix + kx;
						// test if in bounds
						int tst = (x>=0)&&(x<iWidth)&&(y>=0)&&(y<iHeight);
						int iIdx = tst*(y*iWidth_X_channels + x+1); // +1 for padding value
						int kIdx = ky*kWidth + kx + oPerChanIdx*kSize;
						float iVal = iData[iIdx];
						float kVal = kData[kIdx];
						sum += iVal * kVal;
					}
				}
				int oIdx = ox + oy*oWidth + oPerChanIdx*oSize;
///////////////////////////////////////////////////////////////////////
#if defined(IACLIB_CONV2D_ACTIVATION_RELU)
				oData[oIdx] = sum * (sum>0.f);
#endif
#if defined(IACLIB_CONV2D_ACTIVATION_SIGMOID)
				oData[oIdx] = 1.f / (1.f + exp(-sum));
#endif
#if defined(IACLIB_CONV2D_ACTIVATION_SOFTMAX)
				oData[oIdx] = sum;
				// NOTE: softmax will be done after/outside this kernel for now
#endif
#if defined(IACLIB_CONV2D_ACTIVATION_NONE)
				oData[oIdx] = sum;
#endif
///////////////////////////////////////////////////////////////////////
			}
		}
	}
}
#endif