#include <stdlib.h>
#include <stdio.h>
#include <cuda_runtime.h>
#include "../inc/cuda/tools.cuh"
#include "../inc/cuda/fc.cuh"
#include "../inc/tools.h"
#include "../inc/stats.h"

// Comment out to activate in-cuda-kernel debug logs
// #define IACLIB_CUDA_DEBUG_LOGS
#ifdef IACLIB_CUDA_DEBUG_LOGS
#warning IACLIB_CUDA_DEBUG_LOGS active! This impact performances and RT behaviour.
#endif



// include conv2d with activation variants
#define FC_GLOBALMEM_FLAT fc_globalMem_flat_NONE
#define IACLIB_FC_ACTIVATION_NONE
#include "fc_knl.cu"
#undef IACLIB_FC_ACTIVATION_NONE
#undef FC_GLOBALMEM_FLAT

#define FC_GLOBALMEM_FLAT fc_globalMem_flat_RELU
#define IACLIB_FC_ACTIVATION_RELU
#include "fc_knl.cu"
#undef IACLIB_FC_ACTIVATION_RELU
#undef FC_GLOBALMEM_FLAT

#define FC_GLOBALMEM_FLAT fc_globalMem_flat_SIGMOID
#define IACLIB_FC_ACTIVATION_SIGMOID
#include "fc_knl.cu"
#undef IACLIB_FC_ACTIVATION_SIGMOID
#undef FC_GLOBALMEM_FLAT

#define FC_GLOBALMEM_FLAT fc_globalMem_flat_SOFTMAX
#define IACLIB_FC_ACTIVATION_SOFTMAX
#include "fc_knl.cu"
#undef IACLIB_FC_ACTIVATION_SOFTMAX
#undef FC_GLOBALMEM_FLAT












int cuFc_init(CuFcParams* outParams /*out*/, Layer* fcLayer, const Shape3D* inputShape) {
	int rc = IACLIB_SUCCESS;
	CuFcParams* p = outParams; // just to compact things up
	// memset(p, 0, sizeof(CuFcParams));

	p->initialized = false;
	p->isInputAlreadyAllocatedElsewhere = false;

    if (fcLayer->type != FC) {
        ERR(303, "Error: Layer is not a fully connected (FC) layer.");
        return IACLIB_FAIL;
    }
    if (fcLayer->bottom == NULL) {
        ERR(304, "Error: The first layer cannot (well prolly shouldn't) be a fully connected (FC) layer for now.");
        return IACLIB_FAIL;
    }

	p->activation = fcLayer->activation;

	p->deviceInput.shape.width 	= inputShape->width;
	p->deviceInput.shape.height = inputShape->height;
	p->deviceInput.shape.depth 	= inputShape->depth;
	p->deviceOutput.shape.width	= 1;
	p->deviceOutput.shape.height= 1;
	p->deviceOutput.shape.depth	= fcLayer->params.fc.shape.length; // AKA num output neurons

	p->iSize = p->deviceInput.shape.width * p->deviceInput.shape.height * p->deviceInput.shape.depth;

    p->oSize = p->deviceOutput.shape.width * p->deviceOutput.shape.height * p->deviceOutput.shape.depth; // AKA num output neurons
    
	// p->cuBlockGridParams.granularity = fcLayer->granularity;
	// TODO FIXME : redondant!/?
	p->cuBlockGridParams.granularity = fcLayer->cudaParams.cuFcParams.cuBlockGridParams.granularity;

    int weightsSize = fcLayer->params.fc.values_size;

	// LOG_INT(p->iSize);
	// LOG_INT(p->oSize);
	// LOG_INT(weightsSize);
	// LOG_FLOATS(fcLayer->params.fc.values, weightsSize);

	// CAUTION: cuda device reset here. TODO check weather it impact outer scheduling stuff or not.
	// cudaDeviceReset(); // ?
	// WARN("cudaDeviceReset from init. TODO mv this");
	// #warning cudaDeviceReset() right here, right now!
	// CuErrChk( cudaDeviceReset() );

	// gpu mem allocs
	// CuErrChk( cudaMalloc((void **) &p->deviceInputsData, inputsOverallSize * sizeof(INPUT_DATA_TYPE)) );
	p->deviceInput.raw_data = cuGetPreviousLayerOutputPtr(fcLayer);
	if (p->deviceInput.raw_data == NULL) {
		WARN("No existing input for a fully connected layer. Is this really attended? Well we're allocating it anyway");
		CuErrChk( cudaMalloc((void **) &p->deviceInput.raw_data, p->iSize * sizeof(DATA_TYPE)) );
		p->isInputAlreadyAllocatedElsewhere = false;
	} else {
		p->isInputAlreadyAllocatedElsewhere = true;
	}

	int realPlannedOutputsOverallSize = 0;
    cuPlanCudaGridBlockDims_auto(&outParams->cuBlockGridParams, &realPlannedOutputsOverallSize, &outParams->deviceOutput.shape);

	CuErrChk( cudaMalloc((void **) &p->deviceWeightsData, weightsSize * sizeof(WEIGHT_TYPE)) );
	CuErrChk( cudaMalloc((void **) &p->deviceBiasData, p->oSize * sizeof(WEIGHT_TYPE)) );
	// CuErrChk( cudaMalloc((void **) &p->deviceOutput.raw_data, p->oSize * sizeof(DATA_TYPE)) );
	CuErrChk( cudaMalloc((void **) &p->deviceOutput.raw_data, realPlannedOutputsOverallSize * sizeof(DATA_TYPE)) );
	CuErrChk( cudaMalloc((void **) &p->deviceParams, sizeof(CuFcParams)) );

	// cpy/upload this to GPU
	CuErrChk( cudaMemcpy(p->deviceWeightsData, fcLayer->params.fc.values, weightsSize * sizeof(WEIGHT_TYPE), cudaMemcpyHostToDevice) );
	CuErrChk( cudaMemcpy(p->deviceBiasData, fcLayer->params.fc.bias, p->oSize * sizeof(WEIGHT_TYPE), cudaMemcpyHostToDevice) );
	// MUST be the last cpy!
    CuErrChk( cudaMemcpy(p->deviceParams, p, sizeof(CuFcParams), cudaMemcpyHostToDevice) );

	// setup activation func ptr
	switch (p->activation) {
		case RELU:
            p->cuProcessingFunc = &fc_globalMem_flat_RELU;
			break;
		case SIGMOID:
            p->cuProcessingFunc = &fc_globalMem_flat_SIGMOID;
			break;
		case SOFTMAX:
            p->cuProcessingFunc = &fc_globalMem_flat_SOFTMAX;
			break;
		default:
            p->cuProcessingFunc = &fc_globalMem_flat_NONE;
			break;
	}

#ifdef IACLIB_STATS_ACTIVATED
    CuErrChk(cudaEventCreate(&p->cuCpyStartTime));
    CuErrChk(cudaEventCreate(&p->cuKnlStartTime));
    CuErrChk(cudaEventCreate(&p->cuKnlEndTime));
#endif

	outParams->initialized = true;

	return rc;
}



/*******************************************************************************
 * @brief 
 * Free all allocated device memory
 *
 * @param params Pointer to the CuFcParams initialized by cuFc_init(...)
 * @return void
*******************************************************************************/
int cuFc_clean(CuFcParams* params) {
	int rc = IACLIB_SUCCESS;
	if (!params->initialized) {
		ERR(-1000, "CuFcParams must be initialized first!");
	}
	// LOGF("params->initialized:  %i\n", params->initialized);
	// LOG_PTR(params->deviceParams);
	// LOG_PTR(params->deviceOutputsData);
	// LOG_PTR(params->deviceInputsData);
#ifdef IACLIB_STATS_ACTIVATED
	cudaEventDestroy(params->cuKnlEndTime);
	cudaEventDestroy(params->cuKnlStartTime);
	cudaEventDestroy(params->cuCpyStartTime);
#endif
	// free cuda mem
    CuErrChk( cudaFree(params->deviceParams) );
	CuErrChk( cudaFree(params->deviceBiasData) );
	CuErrChk( cudaFree(params->deviceWeightsData) );
	CuErrChk( cudaFree(params->deviceOutput.raw_data) );
	if (params->isInputAlreadyAllocatedElsewhere == false) {
		CuErrChk( cudaFree(params->deviceInput.raw_data) );
	}
	params->initialized = 0;
	// LOG("So far so good?");
	return rc;
}




/*******************************************************************************
 * @brief 
 * Perform the Fully Connected (AKA Linear, AKA InnerProduct) computing on CUDA device.
 *
 * @param params Pointer to the CuFcParams initialized by cuFc_init(...)
 * @return void
*******************************************************************************/
int cuFc(CuFcParams* params) {
	int rc = IACLIB_SUCCESS;
	// cuknl launch
	dim3 dimGrid(params->cuBlockGridParams.numBlocks_x, params->cuBlockGridParams.numBlocks_y);
	dim3 dimBlock(params->cuBlockGridParams.numThreadsPerBlock_x,params->cuBlockGridParams.numThreadsPerBlock_y, params->cuBlockGridParams.numThreadsPerBlock_z);
	
#ifdef IACLIB_STATS_ACTIVATED
	CuErrChk(cudaEventRecord(params->cuKnlStartTime));
#endif
	(*params->cuProcessingFunc)<<<dimGrid,dimBlock>>>(params->deviceParams);
	{
		cudaError_t cudaerr = cudaDeviceSynchronize();
		if (cudaerr != cudaSuccess) {
			WARN("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!");
			WARNF("kernel launch failed with error \"%s\".\n", cudaGetErrorString(cudaerr));
			WARN("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!");
		}
	}

#if 0
	DATA_TYPE* tmp;
    IACLIB_MALLOC(tmp, DATA_TYPE, 
			params->deviceOutput.shape.width * params->deviceOutput.shape.height * params->deviceOutput.shape.depth * sizeof(DATA_TYPE));
	CuErrChk( cudaMemcpy(tmp, params->deviceOutput.raw_data,
			params->deviceOutput.shape.width * params->deviceOutput.shape.height * params->deviceOutput.shape.depth * sizeof(DATA_TYPE), cudaMemcpyDeviceToHost) );
	LOGF("TMP Cuda Output of TMP pool :\n");
	LOG_FLOATS_3D(tmp, params->deviceOutput.shape.width, params->deviceOutput.shape.height, params->deviceOutput.shape.depth);
	IACLIB_FREE(tmp);
#endif

	if (params->activation == SOFTMAX) {
		cuSoftmax<<<1,1>>>(params->deviceOutput.raw_data, params->oSize);
		{
			cudaError_t cudaerr = cudaDeviceSynchronize();
			if (cudaerr != cudaSuccess) {
				WARN("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!");
				WARNF("kernel launch failed with error \"%s\".\n", cudaGetErrorString(cudaerr));
				WARN("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!");
			}
		}
	}

#ifdef IACLIB_STATS_ACTIVATED
	CuErrChk(cudaEventRecord(params->cuKnlEndTime));
	CuErrChk(cudaEventSynchronize(params->cuKnlEndTime)); // TBC
	// #warning cudaDeviceSynchronize() from here!
	// CuErrChk(cudaDeviceSynchronize());

#endif

    return rc;
}



