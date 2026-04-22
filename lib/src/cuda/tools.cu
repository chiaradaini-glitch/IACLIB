// Generic IACLIB CUDA tools/tk funcs

// TODOs:
// - memory managment little helpers
//   * To be able to malloc as much things as possible
//     to avoid blindly rince and repeat : malloc, free, malloc, free
//   * And to avoid malloc on the fly. I'm pretty sure it'll kill RT.

#include "tools.cuh"
#include "conv2d.cuh"
#include "pooling.cuh"
#include "fc.cuh"

#include "tools_knl.cu"

#include "tools.h"


int cuReset() {
    int rc = 0;
    CuErrChk( cudaDeviceReset() );
    return rc;
}

/*******************************************************************************
 * @brief 
 * Do this before running cuConv2d each time you need to MANUALY update/refresh 
 * inputs data.
 *
 * @param newInputsData Pointer to the new DATA3D inputs.
 * @param params Pointer to the CuConvParams initialized by cuConv2d_init(...)
 * @return void
*******************************************************************************/
int cuUpdateDeviceData(DATA3D* deviceDest, DATA3D* hostSrc, int destOffset) {
	int rc = IACLIB_SUCCESS;
    // const int inputsOverallSize = src->shape.width * src->shape.height * src->shape.depth;//
// #ifdef IACLIB_STATS_ACTIVATED
// 	CuErrChk(cudaEventRecord(params->cuCpyStartTime));
// #endif
	// CAUTION: +1 to store padding value trick
	// CuErrChk( cudaMemcpy(params->deviceInputsData, newInputsData->raw_data, inputsOverallSize * sizeof(INPUT_DATA_TYPE), cudaMemcpyHostToDevice) );
	CuErrChk( cudaMemcpy(&deviceDest->raw_data[destOffset], hostSrc->raw_data, (hostSrc->shape.width * hostSrc->shape.height * hostSrc->shape.depth) * sizeof(DATA_TYPE), cudaMemcpyHostToDevice) );
	return rc;
}



/*******************************************************************************
 * @brief 
 * Get/import outputs data back from CUDA device.
 *
 * @param outputsData Pointer to the destination DATA3D. It MUST already be allocated.
 * @param params Pointer to the CuConvParams initialized by cuConv2d_init(...)
 * @return void
*******************************************************************************/
int cuGetDeviceData(DATA3D* hostDest, DATA3D* deviceSrc) {
	int rc = IACLIB_SUCCESS;
    // const int outputsOverallSize = params->oWidth * params->oHeight * params->iDepth * params->nOutputsPerChannel;
	// LOG_INT(outputsOverallSize);
	// get data back from gpu
	CuErrChk(cudaDeviceSynchronize());
	CuErrChk( cudaMemcpy(hostDest->raw_data, deviceSrc->raw_data, 
            (deviceSrc->shape.width * deviceSrc->shape.height * deviceSrc->shape.depth) 
            * sizeof(DATA_TYPE), cudaMemcpyDeviceToHost) );
	return rc;
}


DATA_TYPE* cuGetPreviousLayerOutputPtr(Layer* currentLayer) {
    DATA_TYPE* dptr = NULL;
    if ( currentLayer->bottom != NULL ) {
        Layer* previousLayer = currentLayer->bottom;
        switch (previousLayer->type)
        {
        case CONVOLUTION: {
                CuConvParams* p = &(previousLayer->cudaParams.cuConvParams);
                dptr = p->deviceOutput.raw_data;
            }
            break;
        case POOLING: {
                CuPoolParams* p = &(previousLayer->cudaParams.cuPoolParams);
                dptr = p->deviceOutput.raw_data;
            }
            break;
        case FC: {
                CuFcParams* p = &(previousLayer->cudaParams.cuFcParams);
                dptr = p->deviceOutput.raw_data;
            }
            break;
        default:
            break;
        }

    }
    return dptr;
}


int cuGetPreviousLayerOutputShape3D(Shape3D* shape /*out*/, const Layer* currentLayer) {
    int rc = IACLIB_SUCCESS;
    if ( currentLayer->bottom != NULL ) {
        Layer* previousLayer = currentLayer->bottom;
        Shape3D* s;
        switch (previousLayer->type)
        {
        case CONVOLUTION: {
                s = &(previousLayer->cudaParams.cuConvParams.deviceOutput.shape);
            }
            break;
        case POOLING: {
                s = &(previousLayer->cudaParams.cuPoolParams.deviceOutput.shape);
            }
            break;
        case FC: {
                s = &(previousLayer->cudaParams.cuFcParams.deviceOutput.shape);
            }
            break;
        default:
            ERR(404, "?!");
            break;
        }
        shape->width = s->width;
        shape->height = s->height;
        shape->depth = s->depth;

    } else {
        shape->width = 0;
        shape->height = 0;
        shape->depth = 0;
    }
    // LOG_INT(shape->width);
    // LOG_INT(shape->height);
    // LOG_INT(shape->depth);
    return rc;
}




/////////////////////////////////////////////////////////////////////////////////////////////
// Helpers func used to auto-set cuda threads and blocks config 
int cuPlanCudaGridBlockDim_flat(CuBlockGridParams* p, const Shape3D* outputShape,  const int blockDim_x, const int targetBlockSize) {
    int rc = IACLIB_SUCCESS;
    int oWidth = outputShape->width;
    int oHeight = outputShape->height;
    int oDepth = outputShape->depth;
    int oSize = oWidth*oHeight*oDepth;

	// LOG_INT(oSize);
	// LOG_INT(p->granularity);

    // TODO: make this rock solid.
    // TODO FIXME P1: mem overflow/gardening is expected because of this approx.
    // TODO?: reserve real padding at alloc or do smthg better.
    oSize = (int)ceil((float)oSize/(float)p->granularity); 

    int tblkSize = (targetBlockSize<CUKNL_BLOCK_MAX_THREADS_PER_BLOCK)?targetBlockSize:CUKNL_BLOCK_MAX_THREADS_PER_BLOCK;
    tblkSize = (tblkSize > oSize)?oSize:tblkSize;
    if (blockDim_x > tblkSize) {
        p->numThreadsPerBlock_x = tblkSize;
    } else {
        p->numThreadsPerBlock_x = blockDim_x;
    }
    p->numThreadsPerBlock_y = 1;
    p->numThreadsPerBlock_z = 1;
    p->numBlocks_x = (int)ceil((float)oSize/(float)p->numThreadsPerBlock_x);
    p->numBlocks_y = 1;
	// LOG_INT(oWidth);
	// LOG_INT(oHeight);
	// LOG_INT(oSize);
	// LOG_INT(blockDim_x);
	// LOG_INT(tblkSize);
	// LOG_INT(targetBlockSize);
	// LOG_INT(p->numThreadsPerBlock_x);
	// LOG_INT(p->numThreadsPerBlock_y);
	// LOG_INT(p->numThreadsPerBlock_z);
	// LOG_INT(p->numBlocks_x);
	// LOG_INT(p->numBlocks_y);
    // int currentBlockSize = params->cuNumThreadsPerBlock_x*params->cuNumThreadsPerBlock_y*params->cuNumThreadsPerBlock_z;
    // LOG_INT(currentBlockSize);
    return rc;
}

int cuPlanCudaGridBlockDim_n_block(CuBlockGridParams* p /*out*/, const Shape3D* outputShape, const int blockDim_x, const int n_blocks) {
    int rc = IACLIB_SUCCESS;
    p->numThreadsPerBlock_x = blockDim_x;
    p->numThreadsPerBlock_y = 1;
    p->numThreadsPerBlock_z = 1;
    p->numBlocks_x = n_blocks;
    p->numBlocks_y = 1;

	LOG_INT(p->numThreadsPerBlock_x);
	LOG_INT(p->numThreadsPerBlock_y);
	LOG_INT(p->numThreadsPerBlock_z);
	LOG_INT(p->numBlocks_x);
	LOG_INT(p->numBlocks_y);

    return rc;
}


// Genaral "higher level" way to set blocks and threads dims
// - by default this configure automatically grid and block size according to rules set in here
//     !!! TODO improve this! There is a lot of room for impovement in there.
// - or apply blocks and threads dims config that are forced in the json config file
//     (for benchmarks and test purpose mostly ATM)
int cuPlanCudaGridBlockDims_auto(CuBlockGridParams* p /*out*/, int* realPlannedComputationSize /*out*/, const Shape3D* outputShape /*in*/) {
    int rc = IACLIB_SUCCESS;
    // dims are presumed forced if none of them are 0
	// LOG_INT(p->numThreadsPerBlock_x);
	// LOG_INT(p->numThreadsPerBlock_y);
	// LOG_INT(p->numThreadsPerBlock_z);
	// LOG_INT(p->numBlocks_x);
	// LOG_INT(p->numBlocks_y);

    bool areDimsForced = 0!=(p->numBlocks_x * p->numBlocks_y * p->numThreadsPerBlock_x * p->numThreadsPerBlock_y * p->numThreadsPerBlock_z);

    int oWidth = outputShape->width;
    int oHeight = outputShape->height;
    int oDepth = outputShape->depth;
    int oSize = oWidth*oHeight*oDepth;

    // default: auto
    if (areDimsForced == false) {
        cuPlanCudaGridBlockDim_flat(p, outputShape, oSize, CUKNL_TARGETED_BLOCK_SIZE);

        // int blockDim_x = 1;
        // cuSolveCudaGridBlockDim_flat(p, outputShape, blockDim_x, CUKNL_TARGETED_BLOCK_SIZE);
    } else {
        WARN("Caution! Not all inputs may be processed. Blocks and threads dims are explicitly set in json config file");
    }

    // LOG_INT(areDimsForced);
	// LOG_INT(p->numThreadsPerBlock_x);
	// LOG_INT(p->numThreadsPerBlock_y);
	// LOG_INT(p->numThreadsPerBlock_z);
	// LOG_INT(p->numBlocks_x);
	// LOG_INT(p->numBlocks_y);

    int plannedComputationSize = p->numThreadsPerBlock_x * p->numThreadsPerBlock_y * p->numThreadsPerBlock_z 
            * p->numBlocks_x *p->numBlocks_y
            * p->granularity;

    if (realPlannedComputationSize !=  NULL) {
        *realPlannedComputationSize = plannedComputationSize;
    }

    // check possible overrun
    if (oSize !=  plannedComputationSize) {
        // LOGF("%s|", __FUNCTION__); 
        WARNF( "%s|Caution! Blocks and threads dims do not match functional expected output size\n",__FUNCTION__  );
        WARN( "WIP| TODO TOCHECK: This might lead to memory overflow/gardening.");
    	LOG_INT(oSize);
    	LOG_INT(plannedComputationSize);
    }

    return rc;
}
