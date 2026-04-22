#include <stdlib.h>
#include <stdio.h>
#include <stdarg.h>
#include <string.h>
#include <math.h>

// #include "../inc/tools.h"
// #include "../inc/stats.h"
// #include "../inc/data.h"
// #include "../inc/inference.h"
// #include "../inc/activation.h"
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
#include "inference.cuh"
// tests part
// #include "mnist_dataset/read_mnist.hpp"
#include "../tests/test_tools.h"

// TODO: gather iaclib export funcs in this
// #include "iaclib.h"

// GPU parameters
#define GPU_GRANULARITY 1   // when granularity is fixed

#define GRANULARITY_START 1 // when granularity varies
#define GRANULARITY_END 5   // when granularity varies
#define GRANULARITY_STEP 1  // when granularity varies

#define BLOCKDIM_START 32
#define BLOCKDIM_END 32
#define BLOCKDIM_STEP 1

#define N_BLOCK_START 1
#define N_BLOCK_END 32
#define N_BLOCK_STEP 1

#define NUMBER_OF_TEST_RUNS 100+1
// #define DO_CPU_TEST

// #define TEST_EACH_LOOP
// #define TEST_EACH_LOOP_VERBOSE

// CPU parallel parameters
// #define CPU_GRANULARITY 50


// #define IACLIB_STATS_DETAIL_ACTIVATED
#define IACLIB_STATS_DUMP_TO_CSV






///////////////////////////////////////////////////////////////////////////////


///////////////////////////////////////////////////////////////////////////////

// char images_path[] = "../lib/model/MNIST/t10k-images-idx3-ubyte.gz";
// char labels_path[] = "../lib/model/MNIST/t10k-labels-idx1-ubyte.gz";

// const char json_model_description_path[]= "../lib/model/TEST/example_cnn_model_desc.json";
char json_model_description_path[]= "../lib/model/TEST/test_cnn_model_desc.json";
char dataset_folder_path[]        = "../lib/model/TEST/";
// char csv_model_parameters_path[]  = "../lib/model/TEST/rng_ref_weights.csv";
// char csv_inputs_shape_path[]      = "../lib/model/TEST/rng_ref_inputs_shape.csv";
// char csv_inputs_path[]            = "../lib/model/TEST/rng_ref_inputs.csv";
// char csv_ref_outputs_path[]       = "../lib/model/TEST/rng_ref_outputs.csv";
char* csv_model_parameters_path = NULL;
char* csv_inputs_shape_path = NULL;
char* csv_inputs_path = NULL;
char* csv_ref_outputs_path = NULL;




//////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////
// BENCHMARKS func goes here

#define BENCH_NB_LOOP 1


int cuConvBenchmark(char* jsonModelDescFilePath) {
    printf(".................................................................................\n");
    LOGF("START %s\n", __FUNCTION__);
    int rc = IACLIB_SUCCESS;

    char layerName[] = "conv1";
    // get inputs conf and init inputs buffer
    DATA3D inputs;
    // Shape3D iShape;
    // read_ints_from_csv_file((int*)&(inputs.shape), 3, csv_inputs_shape_path);

    read_layer_input_shape_from_csv_file((int*)&(inputs.shape), 3, layerName, csv_inputs_shape_path);
    LOG_INT(inputs.shape.width);
    LOG_INT(inputs.shape.height);
    LOG_INT(inputs.shape.depth);

    initialize_DATA3D(&inputs, inputs.shape.width, inputs.shape.height, inputs.shape.depth);
    DATA3D refOutputs;
    DATA3D gpuOutputs;


    // init CNN model structure
    LOG("0");
    CNN *cnn = read_model_from_json_file(jsonModelDescFilePath, inputs.shape.width, inputs.shape.height, inputs.shape.depth, nb_classes);
    LOG("10");
    display_cnn(cnn);
    rc = read_weights(cnn, csv_model_parameters_path);

    // Init test stuff
    Layer *convLayer = find_layer(cnn, layerName);

    int nOutputsPerChannel = convLayer->params.kernels.shape.depth;
    int kWidth = convLayer->params.kernels.shape.width;
    int padding = convLayer->params.kernels.padding;
    int stride = convLayer->params.kernels.stride;

    int oWidth	= cuConv2d_getOutputDim(inputs.shape.width, padding, kWidth, stride);
    int oHeight	= cuConv2d_getOutputDim(inputs.shape.height, padding, kWidth, stride);

    // int oDepth  = inputs.shape.depth * nOutputsPerChannel; // number of input channels X number of convs (specific kernels) to do per channel
    int oDepth  = nOutputsPerChannel; // number of input channels X number of convs (specific kernels) to do per channel

    initialize_DATA3D(&refOutputs, oWidth, oHeight, oDepth);
    initialize_DATA3D(&gpuOutputs, oWidth, oHeight, oDepth);

    // fill up test input and output matrixes with reference data
    read_layer_data3D_from_csv_file(&inputs, layerName, csv_inputs_path);
    // read_layer_data3D_from_csv_file(&refOutputs, layerName, csv_ref_outputs_path);
    LOG("CNN model and dataset init done and loaded.");


    ////////////////////////////////////////////////////////////
    // Conv init and process starts here
    ////////////////////////////////////////////////////////////
    // cuReset();
    // LOG("CUDA device reseted.");
    CuConvParams*    convParams = &convLayer->cudaParams.cuConvParams;

    // convLayer->cudaParams.cuConvParams
    cuConv2d_init(convParams /*out*/, convLayer, &inputs.shape);
    LOG("CUDA cuConv2d_init done.");
    
    ////////////////////////////////////////////////////////////
    // processing loop can starts from here
    for (int i=0; i<BENCH_NB_LOOP; ++i) {
        // update/upload inputs to GPU
        cuUpdateDeviceData(&convParams->deviceInput, &inputs, 1);
        LOG("CUDA cuConv2d_updateInputData done.");

        // conv processing
        cuConv2d(convParams);
        LOG("CUDA cuConv2d done.");
    }
    // end of processing loop
    ////////////////////////////////////////////////////////////


    // // optionaly get data/results back to check things up
    // cuGetDeviceData(&gpuOutputs, &convParams->deviceOutput);

    // LOG("CUDA cuConv2d_getOutputsData done.");

    // printf("\n++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n");
    // // LOG("*** Compare PyTorch ref and CUDA results...");
    // if (logComp2Buffs(refOutputs.raw_data, "PyTorch conv results" \
    //                 , gpuOutputs.raw_data, "CUDA conv results", convParams->deviceOutput.shape.width * convParams->deviceOutput.shape.height * convParams->deviceOutput.shape.depth * sizeof(DATA_TYPE)) == TEST_FAIL) {
    //     printf("\t");
    //     LOG_COMP_2_FLOATS(refOutputs.raw_data, "PyTorch conv results" \
    //                     , gpuOutputs.raw_data, "CUDA conv results", convParams->deviceOutput.shape.width * convParams->deviceOutput.shape.height * convParams->deviceOutput.shape.depth);
    // } else {
    //     // LOG("*** SUCCESS !!!");
    // }
    // printf("\n++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n");

    // LOG("Ref PyTorch convolution Outputs:");
    // LOG_FLOATS_3D(refOutputs.raw_data, oWidth, oHeight, oDepth);

    // // printf("cuConv2d_getOutputsData.................................................................................\n");
    // // printf("Ref PyTorch Intputs:\n");
    // // LOG_FLOATS_3D(inputs.raw_data, inputs.shape.width, inputs.shape.height, inputs.shape.depth);
    // // printf("Ref PyTorch kernels:\n");
    // // LOG_FLOATS_3D(cnn->layers->params.kernels.values, kWidth, kWidth, inputs.shape.depth);
    // // printf("Ref PyTorch convolution Outputs:\n");
    // // LOG_FLOATS_3D(refOutputs.raw_data, oWidth, oHeight, oDepth);
    // printf("Cuda convolution Outputs:\n");
    // LOG_FLOATS_3D(gpuOutputs.raw_data, oWidth, oHeight, oDepth);

    ////////////////////////////////////////////////////////////
    // cleanup conv2d CUDA buffs
    cuConv2d_clean(convParams);
    // LOG("CUDA cuConv2d_clean done.");
    // clean CNN model and input data 
    free_model(cnn);
    IACLIB_FREE(inputs.raw_data);

    // cleanup test buffs
    IACLIB_FREE(gpuOutputs.raw_data);
    // IACLIB_FREE(refOutputs.raw_data);

    LOGF("END %s\n", __FUNCTION__);
    return rc;
}









/***************************************************************************************
 * 
 * 
 * 
 **************************************************************************************/
int main(int argc, char *argv[]) {

    char* jsonModelDescFilePath = NULL;
    char* datasetPath = NULL;

    // printf("### argc = %i\n", argc);
    for (int i = 1; i < argc; i++) {
        // printf("###   %s\n", argv[i]);
        if (strcmp(argv[i], "-f") == 0 && (i + 1) < argc) {
            jsonModelDescFilePath = argv[i + 1];
        }
        if (strcmp(argv[i], "-d") == 0 && (i + 1) < argc) {
            datasetPath = argv[i + 1];
        }
    }

    if ( (jsonModelDescFilePath != NULL)) {
        // printf("c|JSON model description file path: %s\n", jsonModelDescFilePath);
    } else {
        printf("Provide a JSON model description file path with arg -f.\n");
        printf("Usage : %s -f <json_model_desc-filepath/>\n", argv[0]);
        jsonModelDescFilePath = json_model_description_path;
        exit(-1);
    }

    if (datasetPath != NULL) {
        size_t len1 = strlen(datasetPath);
        if (datasetPath[len1-1] != '/') {
            // printf("c|Dataset folder: %s\n", datasetPath);
            // lazy append /
            datasetPath[len1] = '/'; // meh
            datasetPath[len1+1] = '\0';  // meh
        }
    } else {
        printf("Provide a dataset folder path with arg -d.\n");
        printf("Usage : %s -d <dataset_folder_path>\n", argv[0]);
        exit(-1);
    }

    char csvModelParametersFile[]  = "rng_ref_weights.csv";
    char csvInputsShapeFile[]      = "rng_ref_inputs_shape.csv";
    char csvInputsFile[]           = "rng_ref_inputs.csv";
    char csvRefOutputsFile[]       = "rng_ref_outputs.csv";

    size_t len1 = strlen(datasetPath);

    size_t len2 = strlen(csvModelParametersFile);
    csv_model_parameters_path = (char *) malloc( len1 + len2 + 1);
    if (csv_model_parameters_path == NULL) {
        fprintf(stderr, "malloc issue\n");
        return -2;
    }
    strncpy(csv_model_parameters_path, datasetPath, len1);
    csv_model_parameters_path[len1] = '\0';
    strncat(csv_model_parameters_path, csvModelParametersFile, len2);
    csv_model_parameters_path[len1 + len2] = '\0';


    len2 = strlen(csvInputsShapeFile);
    csv_inputs_shape_path = (char *) malloc( len1 + len2 + 1);
    if (csv_inputs_shape_path == NULL) {
        fprintf(stderr, "malloc issue\n");
        return -2;
    }
    strncpy(csv_inputs_shape_path, datasetPath, len1);
    csv_inputs_shape_path[len1] = '\0';
    strncat(csv_inputs_shape_path, csvInputsShapeFile, len2);
    csv_inputs_shape_path[len1 + len2] = '\0';


    len2 = strlen(csvInputsFile);
    csv_inputs_path = (char *) malloc( len1 + len2 + 1);
    if (csv_inputs_path == NULL) {
        fprintf(stderr, "malloc issue\n");
        return -2;
    }
    strncpy(csv_inputs_path, datasetPath, len1);
    csv_inputs_path[len1] = '\0';
    strncat(csv_inputs_path, csvInputsFile, len2);
    csv_inputs_path[len1 + len2] = '\0';


    len2 = strlen(csvRefOutputsFile);
    csv_ref_outputs_path = (char *) malloc( len1 + len2 + 1);
    if (csv_ref_outputs_path == NULL) {
        fprintf(stderr, "malloc issue\n");
        return -2;
    }
    strncpy(csv_ref_outputs_path, datasetPath, len1);
    csv_ref_outputs_path[len1] = '\0';
    strncat(csv_ref_outputs_path, csvRefOutputsFile, len2);
    csv_ref_outputs_path[len1 + len2] = '\0';


// char csv_model_parameters_path[]  = "../lib/model/TEST/rng_ref_weights.csv";
// char csv_inputs_shape_path[]      = "../lib/model/TEST/rng_ref_inputs_shape.csv";
// char csv_inputs_path[]            = "../lib/model/TEST/rng_ref_inputs.csv";
// char csv_ref_outputs_path[]       = "../lib/model/TEST/rng_ref_outputs.csv";


    // printf("###   %s\n", csv_model_parameters_path);
    // printf("###   %s\n", csv_inputs_shape_path);
    // printf("###   %s\n", csv_inputs_path);
    // printf("###   %s\n", csv_ref_outputs_path);



    // launch GPU benchmark
    cuConvBenchmark(jsonModelDescFilePath);

    // cleanup
    free(csv_ref_outputs_path);
    free(csv_inputs_path);
    free(csv_inputs_shape_path);
    free(csv_model_parameters_path);

    return 0;
}