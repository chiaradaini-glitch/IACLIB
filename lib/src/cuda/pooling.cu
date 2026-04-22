#include <stdlib.h>
#include <stdio.h>
#include <cuda_runtime.h>
#include "../inc/cuda/tools.cuh"
#include "../inc/cuda/pooling.cuh"
#include "../inc/tools.h"
#include "../inc/stats.h"

// Comment out to activate in-cuda-kernel debug logs
// #define IACLIB_CUDA_DEBUG_LOGS
#ifdef IACLIB_CUDA_DEBUG_LOGS
#warning IACLIB_CUDA_DEBUG_LOGS active! This impact performances and RT behaviour.
#endif



// include pooling with activation variants

// No activation
#define POOL_GLOBALMEM_FLAT pooling_MAX_globalMem_flat_NONE
#define IACLIB_POOL_ACTIVATION_NONE
#define IACLIB_POOL_TYPE_MAX
#include "pooling_knl.cu"
#undef IACLIB_POOL_TYPE_MAX
#undef IACLIB_POOL_ACTIVATION_NONE
#undef POOL_GLOBALMEM_FLAT

#define POOL_GLOBALMEM_FLAT pooling_MIN_globalMem_flat_NONE
#define IACLIB_POOL_ACTIVATION_NONE
#define IACLIB_POOL_TYPE_MIN
#include "pooling_knl.cu"
#undef IACLIB_POOL_TYPE_MIN
#undef IACLIB_POOL_ACTIVATION_NONE
#undef POOL_GLOBALMEM_FLAT

#define POOL_GLOBALMEM_FLAT pooling_AVG_globalMem_flat_NONE
#define IACLIB_POOL_ACTIVATION_NONE
#define IACLIB_POOL_TYPE_AVG
#include "pooling_knl.cu"
#undef IACLIB_POOL_TYPE_AVG
#undef IACLIB_POOL_ACTIVATION_NONE
#undef POOL_GLOBALMEM_FLAT


// Relu
#define POOL_GLOBALMEM_FLAT pooling_MAX_globalMem_flat_RELU
#define IACLIB_POOL_ACTIVATION_RELU
#define IACLIB_POOL_TYPE_MAX
#include "pooling_knl.cu"
#undef IACLIB_POOL_TYPE_MAX
#undef IACLIB_POOL_ACTIVATION_RELU
#undef POOL_GLOBALMEM_FLAT

#define POOL_GLOBALMEM_FLAT pooling_MIN_globalMem_flat_RELU
#define IACLIB_POOL_ACTIVATION_RELU
#define IACLIB_POOL_TYPE_MIN
#include "pooling_knl.cu"
#undef IACLIB_POOL_TYPE_MIN
#undef IACLIB_POOL_ACTIVATION_RELU
#undef POOL_GLOBALMEM_FLAT

#define POOL_GLOBALMEM_FLAT pooling_AVG_globalMem_flat_RELU
#define IACLIB_POOL_ACTIVATION_RELU
#define IACLIB_POOL_TYPE_AVG
#include "pooling_knl.cu"
#undef IACLIB_POOL_TYPE_AVG
#undef IACLIB_POOL_ACTIVATION_RELU
#undef POOL_GLOBALMEM_FLAT


// Sigmoid
#define POOL_GLOBALMEM_FLAT pooling_MAX_globalMem_flat_SIGMOID
#define IACLIB_POOL_ACTIVATION_SIGMOID
#define IACLIB_POOL_TYPE_MAX
#include "pooling_knl.cu"
#undef IACLIB_POOL_TYPE_MAX
#undef IACLIB_POOL_ACTIVATION_SIGMOID
#undef POOL_GLOBALMEM_FLAT

#define POOL_GLOBALMEM_FLAT pooling_MIN_globalMem_flat_SIGMOID
#define IACLIB_POOL_ACTIVATION_SIGMOID
#define IACLIB_POOL_TYPE_MIN
#include "pooling_knl.cu"
#undef IACLIB_POOL_TYPE_MIN
#undef IACLIB_POOL_ACTIVATION_SIGMOID
#undef POOL_GLOBALMEM_FLAT

#define POOL_GLOBALMEM_FLAT pooling_AVG_globalMem_flat_SIGMOID
#define IACLIB_POOL_ACTIVATION_SIGMOID
#define IACLIB_POOL_TYPE_AVG
#include "pooling_knl.cu"
#undef IACLIB_POOL_TYPE_AVG
#undef IACLIB_POOL_ACTIVATION_SIGMOID
#undef POOL_GLOBALMEM_FLAT


// Softmax
#define POOL_GLOBALMEM_FLAT pooling_MAX_globalMem_flat_SOFTMAX
#define IACLIB_POOL_ACTIVATION_SOFTMAX
#define IACLIB_POOL_TYPE_MAX
#include "pooling_knl.cu"
#undef IACLIB_POOL_TYPE_MAX
#undef IACLIB_POOL_ACTIVATION_SOFTMAX
#undef POOL_GLOBALMEM_FLAT

#define POOL_GLOBALMEM_FLAT pooling_MIN_globalMem_flat_SOFTMAX
#define IACLIB_POOL_ACTIVATION_SOFTMAX
#define IACLIB_POOL_TYPE_MIN
#include "pooling_knl.cu"
#undef IACLIB_POOL_TYPE_MIN
#undef IACLIB_POOL_ACTIVATION_SOFTMAX
#undef POOL_GLOBALMEM_FLAT

#define POOL_GLOBALMEM_FLAT pooling_AVG_globalMem_flat_SOFTMAX
#define IACLIB_POOL_ACTIVATION_SOFTMAX
#define IACLIB_POOL_TYPE_AVG
#include "pooling_knl.cu"
#undef IACLIB_POOL_TYPE_AVG
#undef IACLIB_POOL_ACTIVATION_SOFTMAX
#undef POOL_GLOBALMEM_FLAT

// #ifdef IACLIB_CONV2D_ACTIVATION_NONE
// int cuPool_init(CuPoolParams* outParams /*out*/, Layer *convLayer, DATA3D *inputData, DATA3D *outputData) {
int cuPool_init(CuPoolParams* outParams /*out*/, Layer* poolLayer, const Shape3D* inputShape) {
	int rc = IACLIB_SUCCESS;
	CuPoolParams* p = outParams; // just to compact things up
	// memset(p, 0, sizeof(CuPoolParams));

	p->initialized = false;
	p->isInputAlreadyAllocatedElsewhere = false;

    CNNKernels* kp = &(poolLayer->params.kernels); // just to compact things up
	p->activation = poolLayer->activation;
	p->poolType = poolLayer->params.pool.type;
	p->poolSize = kp->shape.width;
	p->stride 	= kp->stride;

	p->deviceInput.shape.width 	= inputShape->width;
	p->deviceInput.shape.height = inputShape->height;
	p->deviceInput.shape.depth 	= inputShape->depth;
    p->deviceOutput.shape.width		= cuPool_getOutputDim(p->deviceInput.shape.width, p->poolSize, p->stride);
    p->deviceOutput.shape.height	= cuPool_getOutputDim(p->deviceInput.shape.height, p->poolSize, p->stride);
	p->deviceOutput.shape.depth		= p->deviceInput.shape.depth;


	p->oSize	= p->deviceOutput.shape.width * p->deviceOutput.shape.height * p->deviceOutput.shape.depth;

	// p->cuBlockGridParams.granularity = poolLayer->granularity;
	// TODO FIXME : redondant!/?
	p->cuBlockGridParams.granularity = poolLayer->cudaParams.cuPoolParams.cuBlockGridParams.granularity;

    const int inputsOverallSize = p->deviceInput.shape.width * p->deviceInput.shape.height * p->deviceInput.shape.depth;//
    // const int outputsOverallSize = p->deviceOutput.shape.width * p->deviceOutput.shape.height * p->deviceOutput.shape.depth;//
	
	int realPlannedOutputsOverallSize = 0;
    cuPlanCudaGridBlockDims_auto(&outParams->cuBlockGridParams, &realPlannedOutputsOverallSize, &outParams->deviceOutput.shape);


	// LOG_INT(p->deviceInput.shape.width);
	// LOG_INT(p->deviceInput.shape.height);
	// LOG_INT(p->deviceInput.shape.depth);
	// LOG_INT(p->deviceOutput.shape.width);
	// LOG_INT(p->deviceOutput.shape.height);
	// LOG_INT(p->deviceOutput.shape.depth);

	// CAUTION: cuda device reset here. TODO check weather it impact outer scheduling stuff or not.
	// cudaDeviceReset(); // ?
	// WARN("cudaDeviceReset from init. TODO mv this");
	// #warning cudaDeviceReset() right here, right now!
	// CuErrChk( cudaDeviceReset() );

	// gpu mem allocs
	// CuErrChk( cudaMalloc((void **) &p->deviceInputsData, inputsOverallSize * sizeof(INPUT_DATA_TYPE)) );
	p->deviceInput.raw_data = cuGetPreviousLayerOutputPtr(poolLayer);
	if (p->deviceInput.raw_data == NULL) {
		WARN("No existing input for a pooling layer. Is this really attended? Well we're allocating it anyway");
		CuErrChk( cudaMalloc((void **) &p->deviceInput.raw_data, inputsOverallSize * sizeof(DATA_TYPE)) );
		p->isInputAlreadyAllocatedElsewhere = false;
	} else {
		p->isInputAlreadyAllocatedElsewhere = true;
	}
	CuErrChk( cudaMalloc((void **) &p->deviceOutput.raw_data, realPlannedOutputsOverallSize * sizeof(DATA_TYPE)) );
	CuErrChk( cudaMalloc((void **) &p->deviceParams, sizeof(CuPoolParams)) );

	// cpy/upload this to GPU
	// MUST be the last cpy!
	CuErrChk( cudaMemcpy(p->deviceParams, p, sizeof(CuPoolParams), cudaMemcpyHostToDevice) );

	// setup activation func ptr
	switch (p->activation) {
		case RELU:
			if (p->poolType == MAX) {
				// LOG("IACLIB_POOL_MAX_ACTIVATION_RELU");
				p->cuProcessingFunc = &pooling_MAX_globalMem_flat_RELU;
			} else if (p->poolType == MIN) {
				// LOG("IACLIB_POOL_MIN_ACTIVATION_RELU");
				p->cuProcessingFunc = &pooling_MIN_globalMem_flat_RELU;
			} else if (p->poolType == AVG) {
				// LOG("IACLIB_POOL_AVG_ACTIVATION_RELU");
				p->cuProcessingFunc = &pooling_AVG_globalMem_flat_RELU;
			} else {
				ERR(404, "???");
			}
			break;
		case SIGMOID:
			if (p->poolType == MAX) {
				// LOG("IACLIB_POOL_MAX_ACTIVATION_SIGMOID");
				p->cuProcessingFunc = &pooling_MAX_globalMem_flat_SIGMOID;
			} else if (p->poolType == MIN) {
				// LOG("IACLIB_POOL_MIN_ACTIVATION_SIGMOID");
				p->cuProcessingFunc = &pooling_MIN_globalMem_flat_SIGMOID;
			} else if (p->poolType == AVG) {
				// LOG("IACLIB_POOL_AVG_ACTIVATION_SIGMOID");
				p->cuProcessingFunc = &pooling_AVG_globalMem_flat_SIGMOID;
			} else {
				ERR(404, "???");
			}
			break;
		case SOFTMAX:
			if (p->poolType == MAX) {
				// LOG("IACLIB_POOL_MAX_ACTIVATION_SOFTMAX");
				p->cuProcessingFunc = &pooling_MAX_globalMem_flat_SOFTMAX;
			} else if (p->poolType == MIN) {
				// LOG("IACLIB_POOL_MIN_ACTIVATION_SOFTMAX");
				p->cuProcessingFunc = &pooling_MIN_globalMem_flat_SOFTMAX;
			} else if (p->poolType == AVG) {
				// LOG("IACLIB_POOL_AVG_ACTIVATION_SOFTMAX");
				p->cuProcessingFunc = &pooling_AVG_globalMem_flat_SOFTMAX;
			} else {
				ERR(404, "???");
			}
			break;
		default:
			if (p->poolType == MAX) {
				// LOG("IACLIB_POOL_MAX_ACTIVATION_NONE");
				p->cuProcessingFunc = &pooling_MAX_globalMem_flat_NONE;
			} else if (p->poolType == MIN) {
				// LOG("IACLIB_POOL_MIN_ACTIVATION_NONE");
				p->cuProcessingFunc = &pooling_MIN_globalMem_flat_NONE;
			} else if (p->poolType == AVG) {
				// LOG("IACLIB_POOL_AVG_ACTIVATION_NONE");
				p->cuProcessingFunc = &pooling_AVG_globalMem_flat_NONE;
			} else {
				ERR(404, "???");
			}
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
 * @param params Pointer to the CuPoolParams initialized by cuPool_init(...)
 * @return void
*******************************************************************************/
int cuPool_clean(CuPoolParams* params) {
	int rc = IACLIB_SUCCESS;
	if (!params->initialized) {
		ERR(-1000, "CuConvParams must be initialized first!");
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
 * Perform the conv2 computing on CUDA device.
 *
 * @param params Pointer to the CuConvParams initialized by cuConv2d_init(...)
 * @return void
*******************************************************************************/
int cuPool(CuPoolParams* params) {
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
	// DATA_TYPE* tmp;
    // IACLIB_MALLOC(tmp, DATA_TYPE, sizeof(DATA_TYPE) * params->oWidth * params->oHeight);
	// CuErrChk( cudaMemcpy(tmp, params->deviceOutputsData, params->oWidth * params->oHeight * params->oDepth * sizeof(OUTPUT_DATA_TYPE), cudaMemcpyDeviceToHost) );
	// LOGF("TMP Cuda Output of TMP pool :\n");
	// LOG_FLOATS_3D(tmp, params->oWidth, params->oHeight, params->oDepth);
	// IACLIB_FREE(tmp);

	if (params->activation == SOFTMAX) {
		cuSoftmax<<<1,1>>>(params->deviceOutput.raw_data, params->deviceOutput.shape.width * params->deviceOutput.shape.height * params->deviceOutput.shape.depth);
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



/*******************************************************************************
 * @brief 
 * Compute 1D output dim of a convolution.
 *
 * @param dimLength
 * @param padding
 * @param kernelSize
 * @param stride
 * @return 1D output dim
*******************************************************************************/
int cuPool_getOutputDim(int dimLength, int poolSize, int stride){
	int dim = (int)( ( dimLength - poolSize ) / stride ) + 1;
	// LOGF("%s|dim: %i\n", __FUNCTION__, dim);
    return dim;
} 	

