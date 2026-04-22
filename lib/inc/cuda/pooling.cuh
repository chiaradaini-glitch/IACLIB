#ifndef IACLIB_POOLING_CUH__
#define IACLIB_POOLING_CUH__

#include "../inc/tools.h"
#include "../inc/stats.h"
#include "config.cuh"
#include "common.cuh"

// #include <cuda_runtime.h>

// #ifdef __cplusplus
// extern "C" {
// #endif


typedef struct CuPoolParams CuPoolParams;

typedef struct CuPoolParams {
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

	// Pooling specific vars
	CuPoolParams* deviceParams; // used to cpy/pass this CuConvParams to a cuda device
	void (*cuProcessingFunc)(const CuPoolParams*);
	int poolType;
	int oSize;
	int poolSize;	// AKA pool size (ie. the diameter of the pool somehow)
	int stride;

} CuPoolParams;


////////////////////////////////////////////////////////////////////////////////////////
// cuConv2d functions
int cuPool_init(CuPoolParams* outParams /*out*/, Layer* convLayer, const Shape3D* inputShape);
int cuPool_clean(CuPoolParams* params);
int cuPool(CuPoolParams* params);
// Perform all in one: the init, one conv and cleanup for testing purpose only.
// int cuPool_all_in_one(Layer *conv_layer, DATA3D *input_data, DATA3D *output_data);


////////////////////////////////////////////////////////////////////////////////////////
// helpers
int cuPool_getOutputDim(int dimLength, int poolSize, int stride);




// #ifdef __cplusplus
// }
// #endif

#endif


