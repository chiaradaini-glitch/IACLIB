// #include <stdlib.h>
// #include <stdio.h>
// #include <cuda_runtime.h>
// // #include "../inc/cuda/tools.cuh"
#include "../inc/cuda/pooling.cuh"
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

// CAUTION! As cuConv2D currently do, this thread func process at least one (depends of granularity)
// data OF EVERY inputs (data at the same adresses of every inputs).
// TLDR: one thread process: 1 atomic-pooling * granularity * number-of-inputs-2d-matrixes 


/*


	|\---|\---|\---    <--- processed in the same thread A
	| \  | \  | \  
	|  \ |  \ |  \ 
	|   ||   ||   |
	 \  | \  | \  |
	  \ |  \ |  \ |
	   \|   \|   \|



	|\---|\---|\---    <--- processed in the same thread A
	| \  | \  | \  
	|  \ |  \ |  \ 
	|   ||   ||   |
	 \  | \  | \  |
	  \ |  \ |  \ |
	   \|   \|   \|

*/

// The other option would be to have one thread doing just: 1 atomic-pooling * granularity.
// It is still in WIP below the #else here

#if 1
__global__ void POOL_GLOBALMEM_FLAT(const CuPoolParams* params) {

	const int iWidth	= params->deviceInput.shape.width;
	const int iHeight	= params->deviceInput.shape.height;
	// const int iWidth_x_Height = iWidth*iHeight;

	const int pSize	= params->poolSize;

	const int stride		= params->stride;
	const DATA_TYPE* iData	= params->deviceInput.raw_data;
	DATA_TYPE* oData		= params->deviceOutput.raw_data;

	const int oWidth	= params->deviceOutput.shape.width;
	const int oHeight	= params->deviceOutput.shape.height;
	const int oWidth_x_Height = oWidth*oHeight;
	const int oSize		= params->deviceOutput.shape.width * params->deviceOutput.shape.height * params->deviceOutput.shape.depth;
	// const int iWidth_mod_pSize = iWidth%pSize;
	// const int iHeight_mod_pSize = iHeight%pSize;

	const int granularity = params->cuBlockGridParams.granularity;
	// printf("oWidth: %i   oSize: %i   pSize: %i   iDepth: %i   granularity: %i\n"
	// 		, oWidth, oSize, pSize, params->deviceInput.shape.depth, granularity);

	// const int iDepth	= params->deviceInput.shape.depth;
	// printf("iWidth: %i iHeight: %i iDepth: %i   oWidth: %i oSize: %i   pSize: %i  granularity: %i\n"
	// 		, iWidth, iHeight, iDepth, oWidth, oSize, pSize, granularity);
	for (int g = 0; g < granularity; ++g) {
		int p = (threadIdx.x + blockIdx.x * blockDim.x)*granularity + g;
		int ox = p%oWidth;
		int oy = (p%oWidth_x_Height)/oWidth;

		int iz = (p%oSize)/(oWidth_x_Height);
		int ix = ox * stride;
		int iy =  oy * stride + iz*(iHeight);

		// int tx1 = ox * stride;
		// int ty1 = oy * stride;
		// printf("p: %i   o: %ix%i   i: %ix%ix%i   t1: %ix%i\n", p, ox, oy, ix,iy,iz, tx1, ty1);
		// const int tstIdx = 4; 
		// if (p==tstIdx) {
		// 	printf("p: %i   o: %ix%i   i: %ix%ix%i   t1: %ix%i\n", p, ox,oy, ix,iy,iz, tx1,ty1);
		// }
#if defined(IACLIB_POOL_TYPE_AVG)
		DATA_TYPE sum = 0;
#else
		DATA_TYPE oVal = iData[iy*iWidth + ix];
#endif
		// for (int dIdx = 0; dIdx < iDepth; ++dIdx){
			for(int ky = 0; ky < pSize; ++ky) {
				int y = iy + ky;
				for(int kx = 0; kx < pSize; ++kx) {
					int x = ix + kx;
					// TODO? test if in bounds?
					// int iIdx = isInBoundaries*(y*iWidth + dIdx*iSize + x);
					// int iIdx = y*iWidth + dIdx*iSize + x;
					int iIdx = y*iWidth + x;

					DATA_TYPE iVal = iData[iIdx];
	#if defined(IACLIB_POOL_TYPE_MAX)
					oVal = (iVal > oVal)?iVal:oVal;
	#endif
	#if defined(IACLIB_POOL_TYPE_AVG)
					sum += iVal;
	#endif
	#if defined(IACLIB_POOL_TYPE_MIN)
					oVal = (iVal < oVal)?iVal:oVal;
	#endif
					// printf("iData[%i]: %lf \t| dIdx: %i\n", iIdx, iData[iIdx], dIdx);
					// printf("iData[%i]: %lf\n", iIdx, iData[iIdx]);
					// printf("%ix%i iData[%i]: %lf\n", x, y, iIdx, iData[iIdx]);
					// printf("%ix%i iData[%i]: %lf\n", kx, ky, iIdx, iData[iIdx]);
					// printf("%i iData[%i]: %lf\n", blockIdx.x, iIdx, iData[iIdx]);
					// if (blockIdx.x==4) {
					// if (p==tstIdx) {
					// 	// printf("%i iData[%i]: %lf\n", blockIdx.x, iIdx, iData[iIdx]);
					// 	printf("%i iData[%i]: %lf      %ix%i\n", blockIdx.x, iIdx, iData[iIdx], x, y);
					// }
				}
			}
			// int oIdx = oy*oWidth + dIdx*oSize + ox; // The +1 is for padding value trick
			// int oIdx = oy*oWidth + ox;
			int oIdx = p;
#if defined(IACLIB_POOL_TYPE_AVG)
			DATA_TYPE oVal = sum/(DATA_TYPE)(pSize*pSize);
#endif

///////////////////////////////////////////////////////////////////////
#if defined(IACLIB_POOL_ACTIVATION_RELU)
			oData[oIdx] = oVal * (oVal>0.f);
#endif
#if defined(IACLIB_POOL_ACTIVATION_SIGMOID)
			oData[oIdx] = 1.f / (1.f + exp(-oVal));
#endif
#if defined(IACLIB_POOL_ACTIVATION_SOFTMAX)
			// // __shared__ DATA_TYPE oVals[blockDim.x * blockDim.y * blockDim.z];
			// __shared__ DATA_TYPE oVals[CUKNL_BLOCK_MAX_THREADS_PER_BLOCK];
			// // oVals[threadIdx.x + blockIdx.x * blockDim.x] = oVal;
			// // int p = (threadIdx.x + blockIdx.x * blockDim.x)*granularity + g;
			// // int ox = p%oWidth;
			// // int oy = (p%oSize)/oWidth;

			// // printf("%i %i\n", threadIdx.x + blockIdx.x * blockDim.x, g);
			
			// oVals[threadIdx.x + blockIdx.x * blockDim.x] = oVal;

			// __syncthreads();

			// DATA_TYPE maxVal = 0.f;
			// for (int i = 0; i < blockDim.x * gridDim.x; ++i) {
			// 	oVal = oVals[i];
			// 	maxVal = ( oVal > maxVal) ? oVal : maxVal;
			// }

			// DATA_TYPE sumExp = 0.f;
			// printf("%i\n", blockDim.x * gridDim.x);
			// // for (int i = 0; i < blockDim.x * blockDim.y * blockDim.z; ++i) {
			// for (int i = 0; i < blockDim.x * gridDim.x; ++i) {
			// 	DATA_TYPE expVal = expf(oVals[i] - maxVal);
			// 	sumExp += expVal;
			// 	oVals[i] = expVal;
			// }
			// __syncthreads();

			// for (int i = 0; i < blockDim.x * gridDim.x; ++i) {
			// 	// oVals[i] - maxVal);
			// 	// sumExp += expVal;
			// 	oVals[i] /= sumExp;
			// }
			// __syncthreads();

			// // oData[oIdx] = expf(oVal - logf(sumExp));
			// // oData[oIdx] = oVal/sumExp;
			// // oData[oIdx] = expf(oVal - maxVal)/sumExp;
			// oData[oIdx] = oVals[threadIdx.x + blockIdx.x * blockDim.x];

			oData[oIdx] = oVal;
			// NOTE: softmax will be done after/outside this kernel for now
#endif
#if defined(IACLIB_POOL_ACTIVATION_NONE)
			oData[oIdx] = oVal;
#endif
			// if (p==tstIdx) {
			// 	// printf("oData[%i]: %lf \t| dIdx: %i\n", oIdx, oData[oIdx], dIdx);
			// 	printf("oData[%i]: %lf\n", oIdx, oData[oIdx]);
			// }

///////////////////////////////////////////////////////////////////////
		// }
	}
}

#else
// TODO: make one thread do 1 atomic-pooling * granularity.

__global__ void POOL_GLOBALMEM_FLAT(const CuPoolParams* params) {

	const int iWidth	= params->deviceInput.shape.width;
	const int iHeight	= params->deviceInput.shape.height;
	const int iDepth	= params->deviceInput.shape.depth;

	const int pSize	= params->poolSize;

	const int stride		= params->stride;
	const DATA_TYPE* iData	= params->deviceInput.raw_data;
	DATA_TYPE* oData		= params->deviceOutput.raw_data;

	const int oWidth	= params->deviceOutput.shape.width;
	const int oSize		= params->deviceOutput.shape.width * params->deviceOutput.shape.height * params->deviceOutput.shape.depth;


	const int granularity = params->cuBlockGridParams.granularity;
	// printf("oWidth: %i   oSize: %i   pSize: %i   iDepth: %i   granularity: %i\n"
	// 		, oWidth, oSize, pSize, params->deviceInput.shape.depth, granularity);
	printf("iWidth: %i iHeight: %i iDepth: %i   oWidth: %i oSize: %i   pSize: %i  granularity: %i\n"
			, iWidth, iHeight, iDepth, oWidth, oSize, pSize, granularity);
	for (int g = 0; g < granularity; ++g) {
		int p = (threadIdx.x + blockIdx.x * blockDim.x)*granularity + g;
		int ox = p%oWidth;
		int oy = (p%oSize)/oWidth;
		// manage padding and/or stride here if requested
		// int ix = ox - padding;
		// int iy = oy - padding;
		// int ix = ox;
		// int iy = oy;
		int ix = ox * stride;
		int iy = oy * stride;
		// printf("p: %i   ox: %i oy: %i   ix: %i iy: %i\n", p, ox, oy, ix, iy);
		int tmpx = iWidth%pSize;
		int tmpy = iHeight%pSize;
		// printf("tmpx: %i  tmpy: %i\n", tmpx, tmpy);
		printf("p: %i   ox: %i oy: %i   ix: %i iy: %i   tmpx: %i tmpy: %i\n", p, ox, oy, ix, iy, tmpx, tmpy);

#if defined(IACLIB_POOL_TYPE_AVG)
		DATA_TYPE sum = 0;
#else
		DATA_TYPE oVal = iData[iy*iWidth + ix];
#endif
		// for (int dIdx = 0; dIdx < iDepth; ++dIdx){
			for(int ky = 0; ky < pSize; ++ky) {
				int y = iy + ky;
				for(int kx = 0; kx < pSize; ++kx) {
					int x = ix + kx;
					// TODO? test if in bounds?
					// int iIdx = isInBoundaries*(y*iWidth + dIdx*iSize + x);
					// int iIdx = y*iWidth + dIdx*iSize + x;
					int iIdx = y*iWidth + x;

					DATA_TYPE iVal = iData[iIdx];
	#if defined(IACLIB_POOL_TYPE_MAX)
					oVal = (iVal > oVal)?iVal:oVal;
	#endif
	#if defined(IACLIB_POOL_TYPE_AVG)
					sum += iVal;
	#endif
	#if defined(IACLIB_POOL_TYPE_MIN)
					oVal = (iVal < oVal)?iVal:oVal;
	#endif
					// printf("iData[%i]: %lf \t| dIdx: %i\n", iIdx, iData[iIdx], dIdx);
					// printf("iData[%i]: %lf\n", iIdx, iData[iIdx]);
					// printf("%ix%i iData[%i]: %lf\n", x, y, iIdx, iData[iIdx]);
					// printf("%ix%i iData[%i]: %lf\n", kx, ky, iIdx, iData[iIdx]);
					// printf("%i iData[%i]: %lf\n", blockIdx.x, iIdx, iData[iIdx]);
					if (blockIdx.x==2) {
						// printf("%i iData[%i]: %lf\n", blockIdx.x, iIdx, iData[iIdx]);
						printf("%i iData[%i]: %lf      %ix%i\n", blockIdx.x, iIdx, iData[iIdx], x, y);
					}
				}
			}
			// int oIdx = oy*oWidth + dIdx*oSize + ox; // The +1 is for padding value trick
			int oIdx = oy*oWidth + ox;
#if defined(IACLIB_POOL_TYPE_AVG)
			DATA_TYPE oVal = sum/(DATA_TYPE)(pSize*pSize);
#endif

///////////////////////////////////////////////////////////////////////
#if defined(IACLIB_POOL_ACTIVATION_RELU)
			oData[oIdx] = oVal * (oVal>0.f);
#endif
#if defined(IACLIB_POOL_ACTIVATION_SIGMOID)
			oData[oIdx] = 1.f / (1.f + exp(-oVal));
#endif
#if defined(IACLIB_POOL_ACTIVATION_SOFTMAX)
			// // __shared__ DATA_TYPE oVals[blockDim.x * blockDim.y * blockDim.z];
			// __shared__ DATA_TYPE oVals[CUKNL_BLOCK_MAX_THREADS_PER_BLOCK];
			// // oVals[threadIdx.x + blockIdx.x * blockDim.x] = oVal;
			// // int p = (threadIdx.x + blockIdx.x * blockDim.x)*granularity + g;
			// // int ox = p%oWidth;
			// // int oy = (p%oSize)/oWidth;

			// // printf("%i %i\n", threadIdx.x + blockIdx.x * blockDim.x, g);
			
			// oVals[threadIdx.x + blockIdx.x * blockDim.x] = oVal;

			// __syncthreads();

			// DATA_TYPE maxVal = 0.f;
			// for (int i = 0; i < blockDim.x * gridDim.x; ++i) {
			// 	oVal = oVals[i];
			// 	maxVal = ( oVal > maxVal) ? oVal : maxVal;
			// }

			// DATA_TYPE sumExp = 0.f;
			// printf("%i\n", blockDim.x * gridDim.x);
			// // for (int i = 0; i < blockDim.x * blockDim.y * blockDim.z; ++i) {
			// for (int i = 0; i < blockDim.x * gridDim.x; ++i) {
			// 	DATA_TYPE expVal = expf(oVals[i] - maxVal);
			// 	sumExp += expVal;
			// 	oVals[i] = expVal;
			// }
			// __syncthreads();

			// for (int i = 0; i < blockDim.x * gridDim.x; ++i) {
			// 	// oVals[i] - maxVal);
			// 	// sumExp += expVal;
			// 	oVals[i] /= sumExp;
			// }
			// __syncthreads();

			// // oData[oIdx] = expf(oVal - logf(sumExp));
			// // oData[oIdx] = oVal/sumExp;
			// // oData[oIdx] = expf(oVal - maxVal)/sumExp;
			// oData[oIdx] = oVals[threadIdx.x + blockIdx.x * blockDim.x];

			oData[oIdx] = oVal;
			// NOTE: softmax will be done after/outside this kernel for now
#endif
#if defined(IACLIB_POOL_ACTIVATION_NONE)
			oData[oIdx] = oVal;
#endif
			// printf("oData[%i]: %lf \t| dIdx: %i\n", oIdx, oData[oIdx], dIdx);
			printf("oData[%i]: %lf\n", oIdx, oData[oIdx]);

///////////////////////////////////////////////////////////////////////
		// }
	}
}
#endif