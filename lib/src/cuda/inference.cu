


#include "tools.h"
#include "stats.h"
#include "data.h"
#include "inference.h"
#include "activation.h"

// cuda part
// #include "../inc/cuda/tools.cuh"
// #include "../inc/cuda/conv2d.cuh"
// #include "../inc/cuda/pooling.cuh"
#include "tools.cuh"
#include "conv2d.cuh"
#include "pooling.cuh"
#include "fc.cuh"

// TODO !!! granularity must be configurable per layer. (make it =1 by default athen put it in the json model desc file)
// TODO ari: make an optionnal func ptr for "cuConv2d_solveCudaGridBlockDim_flat" and other func like this.
// int cuInference_init(const CNN* cnn, Shape3D* const inputShape, const int granularity, optionalFunc_solveCudaGridBlockDim) {
int cuInference_init(const CNN* cnn, Shape3D* const inputShape, const int granularity) {
    int rc = IACLIB_SUCCESS;

    
    //////////////////////////////////////////////////////////////////////////////////////////////////
    // Init all for all layers 
    // Shape3D* currentLayerInputShape = inputShape;
    Shape3D currentLayerInputShape;
    currentLayerInputShape.width = inputShape->width;
    currentLayerInputShape.height = inputShape->height;
    currentLayerInputShape.depth = inputShape->depth;
    int firstLayer = true;
    // DATA3D output[2]; // double buffered output for flipping
    // output[0].raw_data=NULL;
    // output[1].raw_data=NULL;
    // unsigned output_idx = 0;

    // get 1st layer
    Layer *currentLayer = cnn->layers;
    // LOG_PTR(iterator);
    cuReset(); LOG("CUDA device reseted.");
    while ((NULL!=currentLayer) && (rc==IACLIB_SUCCESS)) {
        // LOGF("%s :: %i\n", iterator->name, iterator->type);
        // LOG_PTR(iterator->bottom);
        // LOG_PTR(iterator->top);
        switch (currentLayer->type)
        {
        case CONVOLUTION: {
                // TODO better!
                CuConvParams* p = &(currentLayer->cudaParams.cuConvParams);
                
                // set granularity
                // p->granularity = granularity;

                if (!firstLayer){
                    cuGetPreviousLayerOutputShape3D(&currentLayerInputShape, currentLayer);
                } else {
                    firstLayer = false;
                }

                cuConv2d_init(p /*out*/, currentLayer, &currentLayerInputShape);
                // LOG("CUDA cuConv2d_init done.");

                // set blockDim_x to auto configure block and grid sizes
                // int blockDim_x = 1;
                // cuSolveCudaGridBlockDim_flat(&p->cuBlockGridParams, &p->deviceOutput.shape, blockDim_x, CUKNL_WARP_SIZE);
            }
            break;

        case POOLING: {
                // TODO better!
                CuPoolParams* p = &(currentLayer->cudaParams.cuPoolParams);

                // set granularity
                // p->granularity = granularity;

                if (!firstLayer){
                    cuGetPreviousLayerOutputShape3D(&currentLayerInputShape, currentLayer);
                } else {
                    firstLayer = false;
                }

                cuPool_init(p /*out*/, currentLayer, &currentLayerInputShape);
                // LOG("CUDA cuPool_init done.");
                
                // set blockDim_x to auto configure block and grid sizes
                // int blockDim_x = 1;
                // cuSolveCudaGridBlockDim_flat(&p->cuBlockGridParams, &p->deviceOutput.shape, blockDim_x, CUKNL_WARP_SIZE);
            }
            break;

        case FC: {
                // TODO better!
                CuFcParams* p = &(currentLayer->cudaParams.cuFcParams);

                // set granularity
                // p->granularity = granularity;

                if (!firstLayer){
                    cuGetPreviousLayerOutputShape3D(&currentLayerInputShape, currentLayer);
                } else {
                    firstLayer = false;
                }

                cuFc_init(p /*out*/, currentLayer, &currentLayerInputShape);
                // LOG("CUDA cuFc_init done.");
                
                // set blockDim_x to auto configure block and grid sizes
                // int blockDim_x = 1;
                // cuSolveCudaGridBlockDim_flat(&p->cuBlockGridParams, &p->deviceOutput.shape, blockDim_x, CUKNL_WARP_SIZE);
            }
            break;

        default:
            ERR(404, "?!");
            break;
        }
        // cuGetNextLayerInput3DShape(currentLayerInputShape, currentLayer);
        currentLayer = currentLayer->top;
    }
    return rc;
}


int cuInference_clean(CNN* cnn) {
    int rc = IACLIB_SUCCESS;

    //////////////////////////////////////////////////////////////////////////////////////////////////
    // cleanup all

    Layer* iterator = cnn->layers;
    while ((NULL!=iterator) && (rc==IACLIB_SUCCESS)) {
        switch (iterator->type)
        {
        case CONVOLUTION: {
                CuConvParams* p = &(iterator->cudaParams.cuConvParams);
                cuConv2d_clean(p);
                // LOG("CUDA cuConv2d_clean done.");
            }
            break;
        case POOLING:{
                CuPoolParams* p = &(iterator->cudaParams.cuPoolParams);
                cuPool_clean(p);
                // LOG("CUDA cuPool_clean done.");
            }
            break;
        case FC: {
                CuFcParams* p = &(iterator->cudaParams.cuFcParams);
                cuFc_clean(p);
                // LOG("CUDA cuFc_clean done.");
            }
            break;

        default:
            rc = IACLIB_FAIL;
            break;
        }
        iterator = iterator->top;
    }
    // end of cleanup
    //////////////////////////////////////////////////////////////////////////////////////////////////
    return rc;
}




int cuInference(CNN* cnn, DATA3D* newInputImage) {
    int rc = IACLIB_SUCCESS;

    //////////////////////////////////////////////////////////////////////////////////////////////////
    // inference processing (loops over layers) starts here
    // input = &image;
    Layer* iterator = cnn->layers; // reset iterator
    while ((NULL!=iterator) && (rc==IACLIB_SUCCESS)) {
        switch (iterator->type)
        {
        case CONVOLUTION: {
                CuConvParams* p = &(iterator->cudaParams.cuConvParams);
                if ( iterator->bottom == NULL ) { // ie. first layer?
                    cuUpdateDeviceData(&p->deviceInput, newInputImage, 1);
                }
                cuConv2d(p);
                // LOG("CUDA cuConv2d done.");
               
                // cuConv2d_getOutputsData(&output[output_idx], p);
                // LOGF("Cuda Output of %s:\n", iterator->name);
                // LOG_FLOATS_3D(output[output_idx].raw_data, p->oWidth, p->oHeight, p->oDepth);

                // input = &output[output_idx];
                // output_idx = (output_idx + 1) % 2;
            }
            break;

        case POOLING: {
                // LOG_FLOATS_3D(input[output_idx].raw_data, p->oWidth, p->oHeight, p->oDepth);
                CuPoolParams* p = &(iterator->cudaParams.cuPoolParams);
                if ( iterator->bottom == NULL ) { // ie. first layer?
                    cuUpdateDeviceData(&p->deviceInput, newInputImage, 0);
                }
                cuPool(p);
                // LOG("CUDA cuPool done.");

                // cuPool_getOutputsData(&output[output_idx], p);
                // LOGF("Cuda Output of %s:\n", iterator->name);
                // LOG_FLOATS_3D(output[output_idx].raw_data, p->oWidth, p->oHeight, p->oDepth);

                // input = &output[output_idx];
                // output_idx = (output_idx + 1) % 2;
            }
            break;

        case FC: {
                // LOG_FLOATS_3D(input[output_idx].raw_data, p->oWidth, p->oHeight, p->oDepth);
                CuFcParams* p = &(iterator->cudaParams.cuFcParams);
                if ( iterator->bottom == NULL ) { // ie. first layer?
                    cuUpdateDeviceData(&p->deviceInput, newInputImage, 0);
                }
                cuFc(p);
                // LOG("CUDA cuFc done.");

                // cuFc_getOutputsData(&output[output_idx], p);
                // LOGF("Cuda Output of %s:\n", iterator->name);
                // LOG_FLOATS_3D(output[output_idx].raw_data, 1, 1, p->oSize);

                // input = &output[output_idx];
                // output_idx = (output_idx + 1) % 2;
            }
            break;
        default:
            break;
        }

        iterator = iterator->top;
    }
    // end of processing loop
    //////////////////////////////////////////////////////////////////////////////////////////////////

    return rc;
}




