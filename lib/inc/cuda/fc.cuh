#ifndef IACLIB_FC_CUH__
#define IACLIB_FC_CUH__

#include "../inc/tools.h"
#include "../inc/stats.h"
#include "config.cuh"
#include "common.cuh"

// #include <cuda_runtime.h>

// #ifdef __cplusplus
// extern "C" {
// #endif


typedef struct CuFcParams CuFcParams;

typedef struct CuFcParams {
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

	// Fully connected specific vars
	CuFcParams* deviceParams; // used to cpy/pass this CuConvParams to a cuda device
	void (*cuProcessingFunc)(const CuFcParams*);
	int iSize;	
	int oSize;	
	WEIGHT_TYPE* deviceWeightsData;
	WEIGHT_TYPE* deviceBiasData;

} CuFcParams;


////////////////////////////////////////////////////////////////////////////////////////
// cuConv2d functions
int cuFc_init(CuFcParams* outParams /*out*/, Layer* convLayer, const Shape3D* inputShape);
int cuFc_clean(CuFcParams* params);
int cuFc(CuFcParams* params);
// Perform all in one: the init, one conv and cleanup for testing purpose only.
// int cuFc_all_in_one(Layer *conv_layer, DATA3D *input_data, DATA3D *output_data);


////////////////////////////////////////////////////////////////////////////////////////
// helpers
// int cuFc_getOutputDim(int dimLength, int poolSize, int stride);




// #ifdef __cplusplus
// }
// #endif

#endif


