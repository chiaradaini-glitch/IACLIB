#include <stdlib.h>
#include <stdio.h>
#include <cuda_runtime.h>
#include "../inc/cuda/tools.cuh"
#include "../inc/cuda/conv2d.cuh"
#include "../inc/tools.h"
#include "../inc/stats.h"

// Comment out to activate in-cuda-kernel debug logs
// #define IACLIB_CUDA_DEBUG_LOGS
#ifdef IACLIB_CUDA_DEBUG_LOGS
#warning IACLIB_CUDA_DEBUG_LOGS active! This impact performances and RT behaviour.
#endif



// include conv2d with activation variants
#define CONV2D_GLOBALMEM_FLAT conv2d_globalMem_flat_NONE
#define IACLIB_CONV2D_ACTIVATION_NONE
#include "conv2d_knl.cu"
#undef IACLIB_CONV2D_ACTIVATION_NONE
#undef CONV2D_GLOBALMEM_FLAT

#define CONV2D_GLOBALMEM_FLAT conv2d_globalMem_flat_RELU
#define IACLIB_CONV2D_ACTIVATION_RELU
#include "conv2d_knl.cu"
#undef IACLIB_CONV2D_ACTIVATION_RELU
#undef CONV2D_GLOBALMEM_FLAT

#define CONV2D_GLOBALMEM_FLAT conv2d_globalMem_flat_SIGMOID
#define IACLIB_CONV2D_ACTIVATION_SIGMOID
#include "conv2d_knl.cu"
#undef IACLIB_CONV2D_ACTIVATION_SIGMOID
#undef CONV2D_GLOBALMEM_FLAT

#define CONV2D_GLOBALMEM_FLAT conv2d_globalMem_flat_SOFTMAX
#define IACLIB_CONV2D_ACTIVATION_SOFTMAX
#include "conv2d_knl.cu"
#undef IACLIB_CONV2D_ACTIVATION_SOFTMAX
#undef CONV2D_GLOBALMEM_FLAT






// #ifdef IACLIB_CONV2D_ACTIVATION_NONE
// TODO FIXME : redondancy rly necessary? rm explicit outParams? 
//  -> TODO? int cuConv2d_init(Layer *convLayer /*in-out*/, const Shape3D *inputShape)
int cuConv2d_init(CuConvParams* outParams /*out*/, Layer *convLayer, const Shape3D *inputShape) {
// int cuConv2d_init(CuConvParams* outParams /*out*/, Layer *convLayer, const Shape3D *inputShape) {
	int rc = IACLIB_SUCCESS;
	CuConvParams* p = outParams; // just to compact things up
	// memset(p, 0, sizeof(CuConvParams));

	p->initialized = false;
	p->isInputAlreadyAllocatedElsewhere = false;

    CNNKernels* kp = &(convLayer->params.kernels); // just to compact things up
	p->activation = convLayer->activation;

	p->padding  = kp->padding;
	p->stride 	= kp->stride;
	p->kWidth 	= kp->shape.width;
	p->nOutputsPerChannel 	= kp->shape.depth; // number of outputs (also kernels) per channels

	p->deviceInput.shape.width 	= inputShape->width;
	p->deviceInput.shape.height = inputShape->height;
	p->deviceInput.shape.depth 	= inputShape->depth;
	p->deviceOutput.shape.width		= cuConv2d_getOutputDim(p->deviceInput.shape.width, p->padding, p->kWidth, p->stride);
	p->deviceOutput.shape.height	= cuConv2d_getOutputDim(p->deviceInput.shape.height, p->padding, p->kWidth, p->stride);
	// TODO: FIXME this! Ouput depth should be = wanted num_outputs
	// p->deviceOutput.shape.depth		= p->deviceInput.shape.depth * p->nOutputsPerChannel;
	p->deviceOutput.shape.depth		= p->nOutputsPerChannel;

	p->oWidth_X_Height	= p->deviceOutput.shape.width * p->deviceOutput.shape.height;

	// TODO FIXME : redondant!/?
	p->cuBlockGridParams.granularity = convLayer->cudaParams.cuConvParams.cuBlockGridParams.granularity;

    const int inputsOverallSize = p->deviceInput.shape.width * p->deviceInput.shape.height * p->deviceInput.shape.depth;//
    const int kernelsOverallSize = p->kWidth * p->kWidth  * p->deviceInput.shape.depth * p->deviceOutput.shape.depth;//
    // const int outputsOverallSize = p->oWidth_X_Height * p->deviceOutput.shape.depth;//


	// LOG_INT(p->deviceInput.shape.width);
	// LOG_INT(p->deviceInput.shape.height);
	// LOG_INT(p->deviceInput.shape.depth);
	// LOG_INT(p->deviceOutput.shape.width);
	// LOG_INT(p->deviceOutput.shape.height);
	// LOG_INT(p->deviceOutput.shape.depth);


	// CAUTION: cuda device reset here. TODO check weather it impact outer scheduling stuff or not.
	// cudaDeviceReset(); // ?
	// WARN("cudaDeviceReset from init. TODO mv this");
	// #warning cudaDeviceReset() in here!
	// CuErrChk( cudaDeviceReset() );

	// gpu mem allocs
	// CuErrChk( cudaMalloc((void **) &p->deviceInputsData, inputsOverallSize * sizeof(INPUT_DATA_TYPE)) );
	// CAUTION: +1 to store padding value trick
	// CuErrChk( cudaMalloc((void **) &p->deviceInputsData, inputsOverallSize * sizeof(INPUT_DATA_TYPE)) );
	p->deviceInput.raw_data = cuGetPreviousLayerOutputPtr(convLayer);

	if (p->deviceInput.raw_data == NULL) {
		CuErrChk( cudaMalloc((void **) &p->deviceInput.raw_data, (inputsOverallSize+1) * sizeof(DATA_TYPE)) );
		p->isInputAlreadyAllocatedElsewhere = false;
	} else {
		p->isInputAlreadyAllocatedElsewhere = true;
	}

	int realPlannedOutputsOverallSize = 0;
    cuPlanCudaGridBlockDims_auto(&outParams->cuBlockGridParams, &realPlannedOutputsOverallSize, &outParams->deviceOutput.shape);


	CuErrChk( cudaMalloc((void **) &p->deviceOutput.raw_data, realPlannedOutputsOverallSize * sizeof(DATA_TYPE)) );
	CuErrChk( cudaMalloc((void **) &p->deviceKernelsData, kernelsOverallSize * sizeof(WEIGHT_TYPE)) );
	CuErrChk( cudaMalloc((void **) &p->deviceBiasData, p->nOutputsPerChannel * sizeof(WEIGHT_TYPE)) );
	CuErrChk( cudaMalloc((void **) &p->deviceParams, sizeof(CuConvParams)) );


	// cpy/upload input + knl data to GPU  <- potential significant tons of IOs there
	// CAUTION: +1 to store padding value trick
	DATA_TYPE dummy_padding_value = PADDING_VALUE;
	CuErrChk( cudaMemcpy(p->deviceInput.raw_data, &dummy_padding_value, sizeof(DATA_TYPE), cudaMemcpyHostToDevice) );// TO store padding value
	CuErrChk( cudaMemcpy(p->deviceKernelsData, kp->values, kernelsOverallSize * sizeof(WEIGHT_TYPE), cudaMemcpyHostToDevice) );
	CuErrChk( cudaMemcpy(p->deviceBiasData, kp->bias, p->nOutputsPerChannel * sizeof(WEIGHT_TYPE), cudaMemcpyHostToDevice) );


	// MUST be the last cpy!
	CuErrChk( cudaMemcpy(p->deviceParams, p, sizeof(CuConvParams), cudaMemcpyHostToDevice) );

	// setup activation func ptr
	switch (p->activation) {
		case RELU:
			// LOG("IACLIB_CONV2D_ACTIVATION_RELU");
			p->cuProcessingFunc = &conv2d_globalMem_flat_RELU;
			break;
		case SIGMOID:
			// LOG("IACLIB_CONV2D_ACTIVATION_SIGMOID");
			p->cuProcessingFunc = &conv2d_globalMem_flat_SIGMOID;
			break;
		case SOFTMAX:
			// LOG("IACLIB_CONV2D_ACTIVATION_SOFTMAX");
			p->cuProcessingFunc = &conv2d_globalMem_flat_SOFTMAX;
			break;
		default:
			// LOG("IACLIB_CONV2D_ACTIVATION_NONE");
			p->cuProcessingFunc = &conv2d_globalMem_flat_NONE;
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
 * @param params Pointer to the CuConvParams initialized by cuConv2d_init(...)
 * @return void
*******************************************************************************/
int cuConv2d_clean(CuConvParams* params){
	int rc = IACLIB_SUCCESS;
	if (!params->initialized) {
		ERR(-1000, "CuConvParams must be initialized first!");
	}
	// LOGF("params->initialized:  %i\n", params->initialized);
	// LOG_PTR(params->deviceParams);
	// LOG_PTR(params->deviceBiasData);
	// LOG_PTR(params->deviceKernelsData);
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
	CuErrChk( cudaFree(params->deviceKernelsData) );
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
int cuConv2d(CuConvParams* params) {
	int rc = IACLIB_SUCCESS;
	// cuknl launch
	// LOG_INT(params->cuNumBlocks_x);
	// LOG_INT(params->cuNumBlocks_y);
	// LOG_INT(params->cuNumThreadsPerBlock_x);
	// LOG_INT(params->cuNumThreadsPerBlock_y);
	// LOG_INT(params->cuNumThreadsPerBlock_z);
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
		cuSoftmax<<<1,1>>>(&params->deviceOutput.raw_data[1], params->deviceOutput.shape.width * params->deviceOutput.shape.height * params->deviceOutput.shape.depth);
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
int cuConv2d_getOutputDim(int dimLength, int padding, int kernelSize, int stride){

// Hout​=⌊stride[0]Hin​+2×padding[0]−dilation[0]×(kernel_size[0]−1)−1​+1⌋
// Wout=⌊Win+2×padding[1]−dilation[1]×(kernel_size[1]−1)−1stride[1]+1⌋
// Wout​=⌊stride[1]Win​+2×padding[1]−dilation[1]×(kernel_size[1]−1)−1​+1⌋

    // return (int)( ( dimLength  + padding*2 - (kernelSize-1) ) / stride);
    return (int)( ( ( dimLength  + padding*2 - (kernelSize-1) - 1 ) / stride) + 1);
} 	

