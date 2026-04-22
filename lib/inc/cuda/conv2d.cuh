#ifndef IACLIB_CONV2D_CUH__
#define IACLIB_CONV2D_CUH__

// #include "../inc/tools.h"
// #include "../inc/stats.h"
// #include "tools.h"
#include "stats.h"

#include "config.cuh"
#include "common.cuh"
#include <cuda_runtime.h>

// #ifdef __cplusplus
// extern "C" {
// #endif

// #ifdef IACLIB_WITH_CUDA
// #warning "IACLIB_WITH_CUDA from conv2d.cuh"
// #endif


typedef struct CuConvParams CuConvParams;

typedef struct CuConvParams {
	// common vars
	bool initialized;
	bool isInputAlreadyAllocatedElsewhere;

	int activation;
	DATA3D deviceInput;
	DATA3D deviceOutput;
	CuBlockGridParams cuBlockGridParams;
	void (*cuBlockGridSolverFunc)(CuBlockGridParams* /*out*/, const Shape3D*, const int blockDim_x, const int granularity, const int wantedBlockSize);
#ifdef IACLIB_STATS_ACTIVATED
	cudaEvent_t cuCpyStartTime; // Before copy of inputs driver time 
	cudaEvent_t cuKnlStartTime; // Before kernel execution driver time
	cudaEvent_t cuKnlEndTime; // After kernel execution driver time 
#endif


	// Conv2D specific vars
	CuConvParams* deviceParams; // used to cpy/pass this CuConvParams to a cuda device
	void (*cuProcessingFunc)(const CuConvParams*);

	int oWidth_X_Height;	// size of 2 output part

	int kWidth;	// AKA kernel size (ie. the diameter of the knl somehow)
	
	int nOutputsPerChannel; // number of conv to do = number of conv kernels = number of output
	int stride;
	int padding;
	WEIGHT_TYPE* deviceKernelsData;
	WEIGHT_TYPE* deviceBiasData;

} CuConvParams;

typedef struct Layer Layer;


////////////////////////////////////////////////////////////////////////////////////////
// cuConv2d functions
int cuConv2d_init(CuConvParams* outParams /*out*/, Layer *convLayer, const Shape3D *inputShape);
int cuConv2d_clean(CuConvParams* params);
int cuConv2d(CuConvParams* params);
// Perform all in one: the init, one conv and cleanup for testing purpose only.
int cuConv2d_all_in_one(Layer *conv_layer, DATA3D *input_data, DATA3D *output_data);


////////////////////////////////////////////////////////////////////////////////////////
// helpers
int cuConv2d_getOutputDim(int dimLength, int padding, int kernelSize, int stride);




// #ifdef __cplusplus
// }
// #endif

#endif


