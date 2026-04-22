#include <stdlib.h>
#include <stdio.h>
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
const char json_model_description_path[]= "../lib/model/TEST/test_cnn_model_desc.json";

const char csv_model_parameters_path[]  = "../lib/model/TEST/rng_ref_weights.csv";
const char csv_inputs_shape_path[]      = "../lib/model/TEST/rng_ref_inputs_shape.csv";
const char csv_inputs_path[]            = "../lib/model/TEST/rng_ref_inputs.csv";
const char csv_ref_outputs_path[]       = "../lib/model/TEST/rng_ref_outputs.csv";

// ari: TODO TBC
// This should comes from model desc right? (ie. num outputs of the last fully connected layer)
// Why is this an input for read_model_from_json_file(...)? Isn't it redondant? 
// int nb_classes = 2; // number of expected classes at final output of the inference.




/*******************************************************************************
 * @brief 
 * cuConv test and stats function
 *
*******************************************************************************/
int cuConvTest2() {
    printf(".................................................................................\n");
    LOGF("START %s\n", __FUNCTION__);
    int rc = IACLIB_SUCCESS;

    char layerName[] = "conv1";

    // get inputs conf and init inputs buffer
    DATA3D inputs;
    // Shape3D iShape;
    read_layer_input_shape_from_csv_file((int*)&(inputs.shape), 3, layerName, csv_inputs_shape_path);
    LOG_INT(inputs.shape.width);
    LOG_INT(inputs.shape.height);
    LOG_INT(inputs.shape.depth);
    read_layer_data3D_from_csv_file(&inputs, layerName, csv_inputs_path);

    initialize_DATA3D(&inputs, inputs.shape.width, inputs.shape.height, inputs.shape.depth);
    DATA3D refOutputs;
    DATA3D gpuOutputs;


    // init CNN model structure
    CNN *cnn = read_model_from_json_file(json_model_description_path, inputs.shape.width, inputs.shape.height, inputs.shape.depth, nb_classes);
    // display_cnn(cnn);
    rc = read_weights(cnn, csv_model_parameters_path);

    // Init test stuff
    int nOutputsPerChannel = cnn->layers->params.kernels.shape.depth;
    int kWidth = cnn->layers->params.kernels.shape.width;
    int padding = cnn->layers->params.kernels.padding;
    int stride = cnn->layers->params.kernels.stride;

    int oWidth	= cuConv2d_getOutputDim(inputs.shape.width, padding, kWidth, stride);
    int oHeight	= cuConv2d_getOutputDim(inputs.shape.height, padding, kWidth, stride);

    int oDepth  = nOutputsPerChannel; // number of input channels X number of convs (specific kernels) to do per channel

    initialize_DATA3D(&refOutputs, oWidth, oHeight, oDepth);
    initialize_DATA3D(&gpuOutputs, oWidth, oHeight, oDepth);
	LOG_MALLOCATED_PTR();
    // fill up test input and output matrixes with reference data
    read_layer_data3D_from_csv_file(&refOutputs, layerName, csv_ref_outputs_path);

    LOG("CNN model and dataset init done and loaded.");



    ////////////////////////////////////////////////////////////
    // Conv init and process starts here
    ////////////////////////////////////////////////////////////
    // cuReset(); LOG("CUDA device reseted.");
    
    // init
    CuConvParams    convParams;
    cuConv2d_init(&convParams /*out*/, &cnn->layers[0], &inputs.shape);
    LOG("CUDA cuConv2d_init done.");
    LOGF("Output size: %i\n", convParams.oWidth_X_Height);
    
    ////////////////////////////////////////////////////////////////////////////
    // Run a bunch of runs
    #ifdef IACLIB_STATS_ACTIVATED
    // const int statsSize  = NUMBER_OF_TEST_RUNS*(GRANULARITY_END-GRANULARITY_START+1);
    int statsSize = 0;
    for (int g=GRANULARITY_START; g<=GRANULARITY_END; g+=GRANULARITY_STEP) {
        for (int b=BLOCKDIM_START; b<=BLOCKDIM_END; b+=BLOCKDIM_STEP) {
            for (int n=N_BLOCK_START; n<=N_BLOCK_END; n+=N_BLOCK_STEP) {
                for (int i=1; i<=NUMBER_OF_TEST_RUNS; ++i) {
                    statsSize++;
                }
            }
        }
    }

    IacLibStat* stats;
    IACLIB_MALLOC(stats, IacLibStat, sizeof(IacLibStat) * statsSize);
    LOG_INT(statsSize);
    #endif


    LOG_INT(BLOCKDIM_START);
    LOG_INT(BLOCKDIM_END);
    LOG_INT(BLOCKDIM_STEP);
    LOG_INT(GRANULARITY_START);
    LOG_INT(GRANULARITY_END);
    LOG_INT(GRANULARITY_STEP);
    LOG_INT(N_BLOCK_START);
    LOG_INT(N_BLOCK_END);
    LOG_INT(N_BLOCK_STEP);
    LOG_INT(NUMBER_OF_TEST_RUNS);


    printf("\n\n++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n");
    int s=0;
    for (int g=GRANULARITY_START; g<=GRANULARITY_END; g+=GRANULARITY_STEP) {
        for (int b=BLOCKDIM_START; b<=BLOCKDIM_END; b+=BLOCKDIM_STEP) {
            for (int n=N_BLOCK_START; n<=N_BLOCK_END; n+=N_BLOCK_STEP) {
                convParams.cuBlockGridParams.granularity = g;
                // LOG_INT(convParams.granularity);
                // LOG_INT(convParams.oSize);
                // solveCudaGridBlockDim_flat(&convParams, blockDim_x, CUKNL_WARP_SIZE);
                int blockDim_x = b;
                // solveCudaGridBlockDim_flat(&convParams, blockDim_x, blockDim_x);
                // solveCudaGridBlockDim_n_block(&convParams, blockDim_x, n);
                cuPlanCudaGridBlockDim_n_block(&convParams.cuBlockGridParams /*out*/, NULL, blockDim_x, n);

                for (int i=1; i<=NUMBER_OF_TEST_RUNS; ++i) {
                    // float slice = (float)i*(float)convParams.oSize/(float)convParams.granularity/(float)(NUMBER_OF_TEST_RUNS);
                    // float slice = (float)1*(float)convParams.oSize/(float)convParams.granularity/(float)(NUMBER_OF_TEST_RUNS);
                    // int blockDim_x = (int)ceil(slice)+1;
                    // int blockDim_x = b;
                    // LOG_FLT(slice);
                    // LOG_INT(blockDim_x);
                    // int blockDim_x = i*(convParams.oSize/convParams.granularity/NUMBER_OF_TEST_RUNS) + 1;
                    // solveCudaGridBlockDim(&convParams, blockDim_x, CUKNL_WARP_SIZE);
                    // if( (convParams.cuNumBlocks_x*convParams.cuNumThreadsPerBlock_x) % convParams.oWidth) {
                    //     continue; // skip this one
                    // }
                    #ifdef IACLIB_STATS_ACTIVATED
                    timespec t0 = get_performance_timer();
                    #endif

                    ////////////////////////////////////////////////////////////
                    // upload inputs to GPU
                    // cuConv2d_updateInputData(&inputs, &convParams);
                    cuUpdateDeviceData(&convParams.deviceInput, &inputs, 1);
                    // LOG("CUDA cuConv2d_updateInputData done.");

                    #ifdef IACLIB_STATS_ACTIVATED
                    timespec t1 = get_performance_timer();
                    #endif

                    ////////////////////////////////////////////////////////////
                    // conv processing
                    cuConv2d(&convParams);
                    // LOG("CUDA cuConv2d done.");

                    #ifdef IACLIB_STATS_ACTIVATED
                    timespec t2 = get_performance_timer();
                    

                    stats[s].input_cpy_time       = get_performance_time_diff_in_float_ms(t0, t1);
                    stats[s].computation_time     = get_performance_time_diff_in_float_ms(t1, t2);
                    stats[s].overall_1run_time    = get_performance_time_diff_in_float_ms(t0, t2);
                //     float cuda_input_cpy_time;
                // CuErrChk(cudaEventElapsedTime(&cuda_input_cpy_time, convParams.cuCpyStartTime, convParams.cuKnlStartTime));
                // CuErrChk(cudaEventElapsedTime(&cuda_computation_time[i], convParams.cuKnlStartTime, convParams.cuKnlEndTime));
                // CuErrChk(cudaEventElapsedTime(&cuda_overall_1run_time[i], convParams.cuCpyStartTime, convParams.cuKnlEndTime));
                    
                    
                    CuErrChk(cudaEventElapsedTime(&(stats[s]).cuda_input_cpy_time, convParams.cuCpyStartTime, convParams.cuKnlStartTime));
                    CuErrChk(cudaEventElapsedTime(&(stats[s]).cuda_computation_time, convParams.cuKnlStartTime, convParams.cuKnlEndTime));
                    CuErrChk(cudaEventElapsedTime(&(stats[s]).cuda_overall_1run_time, convParams.cuCpyStartTime, convParams.cuKnlEndTime));
                    // CuErrChk(cudaEventElapsedTime(&stats[s].cuda_computation_time, convParams.cuKnlStartTime, convParams.cuKnlEndTime));
                    // CuErrChk(cudaEventElapsedTime(&stats[s].cuda_overall_1run_time, convParams.cuCpyStartTime, convParams.cuKnlEndTime));
                    // CuErrChk(cudaEventElapsedTime(&(stats[s].cuda_input_cpy_time), convParams.cuCpyStartTime, convParams.cuKnlStartTime));
                    // CuErrChk(cudaEventElapsedTime(&(stats[s].cuda_computation_time), convParams.cuKnlStartTime, convParams.cuKnlEndTime));
                    // CuErrChk(cudaEventElapsedTime(&(stats[s].cuda_overall_1run_time), convParams.cuCpyStartTime, convParams.cuKnlEndTime));
                    stats[s].blockDimX = convParams.cuNumThreadsPerBlock_x;
                    stats[s].blockDimY = convParams.cuNumThreadsPerBlock_y;
                    stats[s].blockDimZ = convParams.cuNumThreadsPerBlock_z;
                    stats[s].gridDimX = convParams.cuNumBlocks_x;
                    stats[s].gridDimY = convParams.cuNumBlocks_y;
                    stats[s].granularity = convParams.granularity;
                    #endif

                    #ifdef TEST_EACH_LOOP
                    // cuConv2d_getOutputsData(&gpuOutputs, &convParams);
                    cuGetDeviceData(&gpuOutputs, &convParams->deviceOutput);

                    #ifdef TEST_EACH_LOOP_VERBOSE
                    printf("bDim(%i, %i, %i) gDim(%i, %i) gra(%i) "
                        , convParams.cuNumThreadsPerBlock_x
                        , convParams.cuNumThreadsPerBlock_y
                        , convParams.cuNumThreadsPerBlock_z
                        , convParams.cuNumBlocks_x
                        , convParams.cuNumBlocks_y
                        , convParams.granularity
                        );
                    if (logComp2Buffs(refOutputs.raw_data, "PyTorch conv results" \
                                    , gpuOutputs.raw_data, "CUDA conv results" \
                                    , convParams.oWidth * convParams.oHeight * convParams.oDepth * sizeof(DATA_TYPE)) == TEST_FAIL) {
                        printf("\t");
                        LOG_COMP_2_FLOATS(refOutputs.raw_data, "PyTorch conv results" \
                                        , gpuOutputs.raw_data, "CUDA conv results" \
                                        , convParams.oWidth * convParams.oHeight * convParams.oDepth);
                    }
                    #else
                    if (comp2Buffs(refOutputs.raw_data, gpuOutputs.raw_data
                            , convParams.oWidth * convParams.oHeight * convParams.oDepth * sizeof(DATA_TYPE)) == TEST_FAIL) {
                        if (comp2Floats(refOutputs.raw_data, gpuOutputs.raw_data
                            , convParams.oWidth * convParams.oHeight * convParams.oDepth) == TEST_FAIL) {
                            ERR(-200, "TEST_FAILED! There is significant diff between ref outputs and outputs produced here.");
                        }
                    }
                    #endif
                    #endif
                    s++;
                }
            }
        }
    }
    printf("\n++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n");
    // LOGF("Inputs dims: %i , %i , %i\n", inputs.shape.width, inputs.shape.height, inputs.shape.depth);
    // LOGF("Outputs dims: %i , %i , %i\n", oWidth, oHeight, oDepth);
    // LOGF("Kernels dims: %i , %i , %i\n", kWidth, cnn->layers->params.kernels.shape.height, cnn->layers->params.kernels.shape.depth);

    #ifdef IACLIB_STATS_ACTIVATED

    double input_cpy_time_sum = 0.f;
    double computation_time_sum = 0.f;
    double overall_1run_time_sum = 0.f;

    double cuda_input_cpy_time_sum = 0.f;
    double cuda_computation_time_sum = 0.f;
    double cuda_overall_1run_time_sum = 0.f;
    #ifdef IACLIB_STATS_DUMP_TO_CSV
    FILE *outFile = fopen("timings.csv", "w");
    fprintf(outFile, "%s,", "input_cpy_time");
    fprintf(outFile, "%s,", "computation_time");
    // fprintf(outFile, "%s,", "overall_1run_time");
    fprintf(outFile, "%s,", "cuda_input_cpy_time");
    fprintf(outFile, "%s,", "cuda_computation_time");
    // fprintf(outFile, "%s,", "cuda_overall_1run_time");
    fprintf(outFile, "%s,", "blockDim_x");
    // fprintf(outFile, "%s,", "blockDim_y");
    // fprintf(outFile, "%s,", "blockDim_z");
    // fprintf(outFile, "%s,", "gridDim_x");
    // fprintf(outFile, "%s,", "gridDim_y");
    fprintf(outFile, "%s", "granularity");
    fprintf(outFile, "\n");
    #endif
    for (int s=0; s<statsSize; ++s) {
        #ifdef IACLIB_STATS_DUMP_TO_CSV
        fprintf(outFile, "%lf,", stats[s].input_cpy_time);
        fprintf(outFile, "%lf,", stats[s].computation_time);
        // fprintf(outFile, "%lf,", stats[s].overall_1run_time);
        fprintf(outFile, "%lf,", stats[s].cuda_input_cpy_time);
        fprintf(outFile, "%lf,", stats[s].cuda_computation_time);
        // fprintf(outFile, "%lf,", stats[s].cuda_overall_1run_time);
        fprintf(outFile, "%i,", stats[s].blockDimX);
        // fprintf(outFile, "%i,", stats[s].blockDimY);
        // fprintf(outFile, "%i,", stats[s].blockDimZ);
        // fprintf(outFile, "%i,", stats[s].gridDimX);
        // fprintf(outFile, "%i,", stats[s].gridDimY);
        fprintf(outFile, "%i", stats[s].granularity);
        fprintf(outFile, "\n");
        #endif
        // process stats
        input_cpy_time_sum      += stats[s].input_cpy_time;
        computation_time_sum    += stats[s].computation_time;
        overall_1run_time_sum   += stats[s].overall_1run_time;

        cuda_input_cpy_time_sum      += stats[s].cuda_input_cpy_time;
        cuda_computation_time_sum    += stats[s].cuda_computation_time;
        cuda_overall_1run_time_sum   += stats[s].cuda_overall_1run_time;

        #ifdef IACLIB_STATS_DETAIL_ACTIVATED
        LOGF("CUDA driver times (ms): cpy: %lf \t conv2d: %lf \t total: %lf \n"
            , stats[s].cuda_input_cpy_time, stats[s].cuda_computation_time, stats[s].cuda_overall_1run_time);
        LOGF("       HOST times (ms): cpy: %lf \t conv2d: %lf \t total: %lf \n"
            , stats[s].input_cpy_time, stats[s].computation_time, stats[s].overall_1run_time);
        #endif
    }
    #ifdef IACLIB_STATS_DUMP_TO_CSV
    fclose(outFile);
    #endif
    float input_cpy_time_mean = (float)( (double)input_cpy_time_sum/(double)statsSize );
    float computation_time_mean = (float)( (double)computation_time_sum/(double)statsSize );
    float overall_1run_time_mean = (float)( (double)overall_1run_time_sum/(double)statsSize );

    float cuda_input_cpy_time_mean = (float)( (double)cuda_input_cpy_time_sum/(double)statsSize );
    float cuda_computation_time_mean = (float)( (double)cuda_computation_time_sum/(double)statsSize );
    float cuda_overall_1run_time_mean = (float)( (double)cuda_overall_1run_time_sum/(double)statsSize );
    
    printf("\n");
    LOGF("CUDA driver mean times (ms): cpy: %f \t conv2d: %f \t total: %f \n"
        , cuda_input_cpy_time_mean, cuda_computation_time_mean, cuda_overall_1run_time_mean);
    LOGF("       HOST mean times (ms): cpy: %f \t conv2d: %f \t total: %f \n"
        , input_cpy_time_mean, computation_time_mean, overall_1run_time_mean);

    #endif


    ////////////////////////////////////////////////////////////
    // get data back to check things up
    cuGetDeviceData(&gpuOutputs, &convParams.deviceOutput);
    LOG("CUDA cuConv2d_getOutputsData done.");

// LOG("Ref PyTorch convolution Outputs:");
// LOG_FLOATS_3D(refOutputs.raw_data, oWidth, oHeight, oDepth);

// printf("cuConv2d_getOutputsData.................................................................................\n");
// printf("Ref PyTorch Intputs:\n");
// LOG_FLOATS_3D(inputs.raw_data, inputs.shape.width, inputs.shape.height, inputs.shape.depth);
// printf("Ref PyTorch kernels:\n");
// LOG_FLOATS_3D(cnn->layers->params.kernels.values, kWidth, kWidth, inputs.shape.depth);
// printf("Ref PyTorch convolution Outputs:\n");
// LOG_FLOATS_3D(refOutputs.raw_data, oWidth, oHeight, oDepth);
// printf("Cuda convolution Outputs:\n");
// LOG_FLOATS_3D(gpuOutputs.raw_data, oWidth, oHeight, oDepth);
// printf(".................................................................................\n");



    // ########################################################################
    // Print inputs and weight data
    #if 0
    printf("\n\n");
    printf("Ref PyTorch Intputs:\n");
    // LOG_FLOATS(refOutputs.raw_data, conv_output_size);
    LOG_FLOATS_3D(inputs.raw_data, inputs.shape.width, inputs.shape.height, inputs.shape.depth);

    printf("Ref PyTorch kernels:\n");
    // LOG_FLOATS(refOutputs.raw_data, conv_output_size);
    LOG_FLOATS_3D(cnn->layers->params.kernels.values, kWidth, kWidth, inputs.shape.depth);
    printf("\n");
    #endif
    #if 0
    // ########################################################################
    // Print ref, CUDA and CPU outputs
    printf("Ref PyTorch convolution Outputs:\n");
    // LOG_FLOATS(refOutputs.raw_data, conv_output_size);
    LOG_FLOATS_3D(refOutputs.raw_data, oWidth, oHeight, oDepth);
    printf("Cuda convolution Outputs:\n");
    // LOG_FLOATS(gpuOutputs.raw_data, conv_output_size);
    LOG_FLOATS_3D(gpuOutputs.raw_data, oWidth, oHeight, oDepth);
    #endif




    ////////////////////////////////////////////////////////////
    // gathers and log stats
    int oOverallSize = convParams.deviceOutput.shape.width * convParams.deviceOutput.shape.height * convParams.deviceOutput.shape.depth;
    // LOG_INT(oOverallSize);
    // int conv_output_size = oWidth * oHeight * oDepth;

    // LOGF("CUDA conv2d execution    - Elapsed time in: %ld ns\n", 
    //     get_performance_time_diff_in_ns(cuConv2d_start_time, cuConv2d_end_time));
    // LOGF("Overall upload+conv2d   - Elapsed time in: %ld ns\n", 
    //     get_performance_time_diff_in_ns(real_life_process_start_time, cuConv2d_end_time));
    // Compare CUDA results to ref
    #ifndef TEST_EACH_LOOP
    printf("\n");
    LOG("***********************************************************************");
    LOG("*** Compare PyTorch ref and CUDA results");
    if (logComp2Buffs(refOutputs.raw_data, "PyTorch conv results" \
                    , gpuOutputs.raw_data, "CUDA conv results", oOverallSize * sizeof(DATA_TYPE)) == TEST_FAIL) {
        LOG_COMP_2_FLOATS(refOutputs.raw_data, "PyTorch conv results" \
                        , gpuOutputs.raw_data, "CUDA conv results", oOverallSize);
        // logComp2Floats( (float*)refOutputs.raw_data, "PyTorch conv results", (float*)gpuOutputs.raw_data, "CUDA conv results", 3);
    } else {
    LOG("*** SUCCESS !!!");
    }
    LOG("***********************************************************************");
    #endif


    ////////////////////////////////////////////////////////////
    // cleanup conv2d CUDA buffs
    cuConv2d_clean(&convParams);
    // LOG("CUDA cuConv2d_clean done.");
    // clean CNN model and input data 
    free_model(cnn);
    IACLIB_FREE(inputs.raw_data);


    // cleanup test buffs
    #ifdef IACLIB_STATS_ACTIVATED
    IACLIB_FREE(stats);
    #endif
    IACLIB_FREE(gpuOutputs.raw_data);
    IACLIB_FREE(refOutputs.raw_data);

    LOGF("END %s\n", __FUNCTION__);
    return rc;
}



/*******************************************************************************
 * @brief 
 * Sample cuConv test function
 *
*******************************************************************************/
int cuConvTest1() {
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
    CNN *cnn = read_model_from_json_file(json_model_description_path, inputs.shape.width, inputs.shape.height, inputs.shape.depth, nb_classes);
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
    read_layer_data3D_from_csv_file(&refOutputs, layerName, csv_ref_outputs_path);
    LOG("CNN model and dataset init done and loaded.");


    ////////////////////////////////////////////////////////////
    // Conv init and process starts here
    ////////////////////////////////////////////////////////////
    // cuReset();
    // LOG("CUDA device reseted.");
    CuConvParams    convParams;


    cuConv2d_init(&convParams /*out*/, convLayer, &inputs.shape);
    // force hard-coded granularity here?
    // convParams.cuBlockGridParams.granularity = 1;
    
    LOG("CUDA cuConv2d_init done.");
    
    // set blockDim_x to auto configure block and grid sizes
    // int blockDim_x = 1;
    // cuPlanCudaGridBlockDim_flat(&convParams.cuBlockGridParams, &convParams.deviceOutput.shape, blockDim_x, CUKNL_WARP_SIZE);

    ////////////////////////////////////////////////////////////
    // processing loop can starts from here
    // update/upload inputs to GPU
    cuUpdateDeviceData(&convParams.deviceInput, &inputs, 1);
    LOG("CUDA cuConv2d_updateInputData done.");

    // conv processing
    cuConv2d(&convParams);
    LOG("CUDA cuConv2d done.");
    // end of processing loop
    ////////////////////////////////////////////////////////////


    // optionaly get data/results back to check things up
    cuGetDeviceData(&gpuOutputs, &convParams.deviceOutput);

    LOG("CUDA cuConv2d_getOutputsData done.");

    printf("\n++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n");
    // LOG("*** Compare PyTorch ref and CUDA results...");
    if (logComp2Buffs(refOutputs.raw_data, "PyTorch conv results" \
                    , gpuOutputs.raw_data, "CUDA conv results", convParams.deviceOutput.shape.width * convParams.deviceOutput.shape.height * convParams.deviceOutput.shape.depth * sizeof(DATA_TYPE)) == TEST_FAIL) {
        printf("\t");
        LOG_COMP_2_FLOATS(refOutputs.raw_data, "PyTorch conv results" \
                        , gpuOutputs.raw_data, "CUDA conv results", convParams.deviceOutput.shape.width * convParams.deviceOutput.shape.height * convParams.deviceOutput.shape.depth);
    } else {
        // LOG("*** SUCCESS !!!");
    }
    printf("\n++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n");

    LOG("Ref PyTorch convolution Outputs:");
    LOG_FLOATS_3D(refOutputs.raw_data, oWidth, oHeight, oDepth);

    // printf("cuConv2d_getOutputsData.................................................................................\n");
    // printf("Ref PyTorch Intputs:\n");
    // LOG_FLOATS_3D(inputs.raw_data, inputs.shape.width, inputs.shape.height, inputs.shape.depth);
    // printf("Ref PyTorch kernels:\n");
    // LOG_FLOATS_3D(cnn->layers->params.kernels.values, kWidth, kWidth, inputs.shape.depth);
    // printf("Ref PyTorch convolution Outputs:\n");
    // LOG_FLOATS_3D(refOutputs.raw_data, oWidth, oHeight, oDepth);
    printf("Cuda convolution Outputs:\n");
    LOG_FLOATS_3D(gpuOutputs.raw_data, oWidth, oHeight, oDepth);

    ////////////////////////////////////////////////////////////
    // cleanup conv2d CUDA buffs
    cuConv2d_clean(&convParams);
    // LOG("CUDA cuConv2d_clean done.");
    // clean CNN model and input data 
    free_model(cnn);
    IACLIB_FREE(inputs.raw_data);

    // cleanup test buffs
    IACLIB_FREE(gpuOutputs.raw_data);
    IACLIB_FREE(refOutputs.raw_data);

    LOGF("END %s\n", __FUNCTION__);
    return rc;
}


/***************************************************************************************
 * 
 * 
 * 
 **************************************************************************************/
int cpuConvTest() {
    printf(".................................................................................\n");
    LOGF("START %s\n", __FUNCTION__);
    int rc = IACLIB_SUCCESS;

    char layerName[] = "conv1";
    // get inputs conf and init inputs buffer
    DATA3D inputs;
    read_ints_from_csv_file((int*)&(inputs.shape), 3, csv_inputs_shape_path);
    initialize_DATA3D(&inputs, inputs.shape.width, inputs.shape.height, inputs.shape.depth);
    DATA3D refOutputs;
    DATA3D cpuOutputs;

    CNN *cnn = read_model_from_json_file(json_model_description_path, inputs.shape.width, inputs.shape.height, inputs.shape.depth, nb_classes);
    bool success = read_weights(cnn, csv_model_parameters_path);
    // display_cnn(cnn);
    

    Layer* firstLayer = cnn->layers;

    int oWidth = firstLayer->data.shape.width;
    int oHeight = firstLayer->data.shape.height;
    int oDepth = firstLayer->data.shape.depth;
    LOG_INT(oWidth);
    LOG_INT(oHeight);
    LOG_INT(oDepth);

    initialize_DATA3D(&refOutputs, oWidth, oHeight, oDepth);
    read_layer_data3D_from_csv_file(&refOutputs, layerName, csv_ref_outputs_path);

    initialize_DATA3D(&cpuOutputs, oWidth, oHeight, oDepth);
    
    // load inputs
    read_layer_data3D_from_csv_file(&inputs, layerName, csv_inputs_path);

    ////////////////////////////////////////////////////////////////////////////////////
    #ifdef IACLIB_STATS_ACTIVATED
    IacLibStat* stats;
    IACLIB_MALLOC(stats, IacLibStat, sizeof(IacLibStat) * NUMBER_OF_TEST_RUNS);
    for (int r=0; r<NUMBER_OF_TEST_RUNS; ++r) {
    timespec t0 = get_performance_timer();
    #endif

    // do conv2d
    conv(firstLayer, &inputs, &cpuOutputs);
    apply_activation(&cpuOutputs, firstLayer->activation);

    #ifdef IACLIB_STATS_ACTIVATED
    timespec t1 = get_performance_timer();
    stats[r].computation_time = get_performance_time_diff_in_float_ms(t0, t1);
    }
    for (int r=0; r<NUMBER_OF_TEST_RUNS; ++r) {
        LOGF("       HOST times (ms): conv2d: %lf\n", stats[r].computation_time);
    }
    IACLIB_FREE(stats);
    #endif
    ////////////////////////////////////////////////////////////////////////////////////


    printf("\n\n++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n");
    if (logComp2Buffs(refOutputs.raw_data, "PyTorch conv results" \
                    , cpuOutputs.raw_data, "CPU conv results", oWidth * oHeight * oDepth * sizeof(DATA_TYPE)) == TEST_FAIL) {
        // printf("\t");
        LOG_COMP_2_FLOATS(refOutputs.raw_data, "PyTorch conv results" \
                        , cpuOutputs.raw_data, "CPU conv results", oWidth * oHeight * oDepth);
        ;
    }
    printf("\n++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n");
    // printf(".................................................................................\n");
    // LOG("Ref PyTorch convolution Outputs:");
    // LOG_FLOATS_3D(refOutputs.raw_data, oWidth, oHeight, oDepth);

    // // printf("Ref PyTorch Intputs:\n");
    // // LOG_FLOATS_3D(inputs.raw_data, inputs.shape.width, inputs.shape.height, inputs.shape.depth);
    // // printf("Ref PyTorch kernels:\n");
    // // LOG_FLOATS_3D(cnn->layers->params.kernels.values, kWidth, kWidth, inputs.shape.depth);
    // // printf("Ref PyTorch convolution Outputs:\n");
    // // LOG_FLOATS_3D(refOutputs.raw_data, oWidth, oHeight, oDepth);
    // printf("CPU convolution Outputs:\n");
    // LOG_FLOATS_3D(cpuOutputs.raw_data, oWidth, oHeight, oDepth);
    // printf(".................................................................................\n");
    LOGF("END %s\n", __FUNCTION__);

    return rc;
}



////////////////////////////////////////////////////////////////////////////////////////
/*******************************************************************************
 * @brief 
 * Sample cuPool test function
 *
*******************************************************************************/
int cuPoolTest1() {
    printf(".................................................................................\n");
    LOGF("START %s\n", __FUNCTION__);
    int rc = IACLIB_SUCCESS;

    char layerName[] = "pool1";

    // get inputs conf and init inputs buffer
    DATA3D inputs;

    read_layer_input_shape_from_csv_file((int*)&(inputs.shape), 3, layerName, csv_inputs_shape_path);
    LOG_INT(inputs.shape.width);
    LOG_INT(inputs.shape.height);
    LOG_INT(inputs.shape.depth);
    initialize_DATA3D(&inputs, inputs.shape.width, inputs.shape.height, inputs.shape.depth);
    DATA3D refOutputs;
    DATA3D gpuOutputs;


    // init CNN model structure
    CNN *cnn = read_model_from_json_file(json_model_description_path, inputs.shape.width, inputs.shape.height, inputs.shape.depth, nb_classes);
    // display_cnn(cnn);

    // Init test stuff
    Layer *poolLayer = find_layer(cnn, layerName);
    int poolSize = poolLayer->params.kernels.shape.width;
    int stride = poolLayer->params.kernels.stride;

    int oWidth	= cuPool_getOutputDim(inputs.shape.width, poolSize, stride);
    int oHeight	= cuPool_getOutputDim(inputs.shape.height, poolSize, stride);
    int oDepth  = inputs.shape.depth;
    initialize_DATA3D(&refOutputs, oWidth, oHeight, oDepth);
    initialize_DATA3D(&gpuOutputs, oWidth, oHeight, oDepth);

    // fill up test input and output matrixes with reference data
    read_layer_data3D_from_csv_file(&inputs, layerName, csv_inputs_path);
    read_layer_data3D_from_csv_file(&refOutputs, layerName, csv_ref_outputs_path);

    LOG("CNN model and dataset init done and loaded.");


    ////////////////////////////////////////////////////////////
    // Conv init and process starts here
    ////////////////////////////////////////////////////////////
    // cuReset();
    // LOG("CUDA device reseted.");
    CuPoolParams    poolParams = {0};

    cuPool_init(&poolParams /*out*/, poolLayer, &inputs.shape);
    LOG("CUDA cuPool_init done.");
    
    // set blockDim_x to auto configure block and grid sizes
    // int blockDim_x = 1;
    // cuSolveCudaGridBlockDim_flat(&poolParams.cuBlockGridParams, &poolParams.deviceOutput.shape, blockDim_x, CUKNL_WARP_SIZE);

    ////////////////////////////////////////////////////////////
    // processing loop can starts from here
    // update/upload inputs to GPU
    cuUpdateDeviceData(&poolParams.deviceInput, &inputs, 0);
    LOG("CUDA cuPool_updateInputData done.");


    // printf("Ref PyTorch Intputs:\n");
    // LOG_FLOATS_3D(inputs.raw_data, inputs.shape.width, inputs.shape.height, inputs.shape.depth);



    // pool processing
    cuPool(&poolParams);
    LOG("CUDA cuPool done.");
    // end of processing loop
    ////////////////////////////////////////////////////////////

    LOG("cuPool_getOutputsData...");
    // optionaly get data/results back to check things up
    cuGetDeviceData(&gpuOutputs, &poolParams.deviceOutput);
    LOG("CUDA cuPool_getOutputsData done.");

    printf("\n++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n");
    // LOG("*** Compare PyTorch ref and CUDA results...");
    if (logComp2Buffs(refOutputs.raw_data, "PyTorch pool results" \
                    , gpuOutputs.raw_data, "CUDA pool results", poolParams.deviceOutput.shape.width * poolParams.deviceOutput.shape.height * poolParams.deviceOutput.shape.depth * sizeof(DATA_TYPE)) == TEST_FAIL) {
        printf("\t");
        LOG_COMP_2_FLOATS(refOutputs.raw_data, "PyTorch pool results" \
                        , gpuOutputs.raw_data, "CUDA pool results", poolParams.deviceOutput.shape.width * poolParams.deviceOutput.shape.height * poolParams.deviceOutput.shape.depth);
    } else {
        // LOG("*** SUCCESS !!!");
    }
    printf("\n++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n");

    LOG("Ref PyTorch pooling Outputs:");
    LOG_FLOATS_3D(refOutputs.raw_data, oWidth, oHeight, oDepth);

    // printf("cuConv2d_getOutputsData.................................................................................\n");
    // printf("Intputs:\n");
    // LOG_FLOATS_3D(inputs.raw_data, inputs.shape.width, inputs.shape.height, inputs.shape.depth);
    // printf("Ref PyTorch kernels:\n");
    // LOG_FLOATS_3D(cnn->layers->params.kernels.values, kWidth, kWidth, inputs.shape.depth);
    // printf("Ref PyTorch convolution Outputs:\n");
    // LOG_FLOATS_3D(refOutputs.raw_data, oWidth, oHeight, oDepth);

    printf("Cuda pooling Outputs:\n");
    LOG_FLOATS_3D(gpuOutputs.raw_data, oWidth, oHeight, oDepth);

    ////////////////////////////////////////////////////////////
    // cleanup conv2d CUDA buffs
    cuPool_clean(&poolParams);
    // LOG("CUDA cuPool_clean done.");
    // clean CNN model and input data 
    free_model(cnn);
    IACLIB_FREE(inputs.raw_data);

    // cleanup test buffs
    IACLIB_FREE(gpuOutputs.raw_data);
    IACLIB_FREE(refOutputs.raw_data);

    LOGF("END %s\n", __FUNCTION__);
    return rc;
}





int testAndCompareInferenceResults(CNN* cnn) {
    int rc = IACLIB_SUCCESS;
    // count nb of layers
    Layer* iterator = cnn->layers; // reset iterator
    int nb_layers = 0;
    while ((NULL!=iterator) && (rc==IACLIB_SUCCESS)) {
        nb_layers++;
        iterator = iterator->top;
    }

    DATA3D gpuInputs[nb_layers];
    DATA3D refInputs[nb_layers];
    DATA3D gpuOutputs[nb_layers];
    DATA3D refOutputs[nb_layers];
    int outputSizes[nb_layers]; 
    for (int i=0; i<nb_layers; i++){
        gpuInputs[i].raw_data=NULL;
        refInputs[i].raw_data=NULL;
        gpuOutputs[i].raw_data=NULL;
        refOutputs[i].raw_data=NULL;
        outputSizes[i] = 0;
    }

    //////////////////////////////////////////////////////////////////////////////////////////////////
    // tests compare & check loop
    iterator = cnn->layers; // reset iterator
    int layer_counter = 0;
    while ((NULL!=iterator) && (rc==IACLIB_SUCCESS)) {
        DATA3D* inputData;
        DATA3D* outputData;
        switch (iterator->type)
        {
        case CONVOLUTION: {
                inputData = &iterator->cudaParams.cuConvParams.deviceInput;
                outputData = &iterator->cudaParams.cuConvParams.deviceOutput;
            }
            break;

        case POOLING: {
                inputData = &iterator->cudaParams.cuConvParams.deviceInput;
                outputData = &iterator->cudaParams.cuPoolParams.deviceOutput;
            }
            break;

        case FC: {
                inputData = &iterator->cudaParams.cuConvParams.deviceInput;
                outputData = &iterator->cudaParams.cuFcParams.deviceOutput;
            }
            break;

        default:
            ERR(404, "?!");
            break;
        }
        IACLIB_INIT_DATA3D(gpuOutputs[layer_counter], outputData->shape.width, outputData->shape.height, outputData->shape.depth);
        cuGetDeviceData(&gpuOutputs[layer_counter], outputData);
        IACLIB_INIT_DATA3D(refOutputs[layer_counter], outputData->shape.width, outputData->shape.height, outputData->shape.depth);
        outputSizes[layer_counter] = outputData->shape.width * outputData->shape.height * outputData->shape.depth;

        if (refOutputs[layer_counter].raw_data != NULL) {
            read_layer_data3D_from_csv_file(&refOutputs[layer_counter], iterator->name, csv_ref_outputs_path);
            printf("\n%s ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n", iterator->name);
            if (logComp2Buffs(refOutputs[layer_counter].raw_data, "PyTorch ref results" \
                            , gpuOutputs[layer_counter].raw_data, "IACLIB CUDA results", outputSizes[layer_counter] * sizeof(DATA_TYPE)) == TEST_FAIL) {
                // printf("\t");
                LOG_COMP_2_FLOATS(refOutputs[layer_counter].raw_data, "PyTorch ref results" \
                                , gpuOutputs[layer_counter].raw_data, "IACLIB CUDA results", outputSizes[layer_counter]);
            }
            printf("++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n");
        } else {
            WARN("WTF");
        }

#if 0
        IACLIB_INIT_DATA3D(gpuInputs[layer_counter], inputData->shape.width, inputData->shape.height, inputData->shape.depth);
        cuGetDeviceData(&gpuInputs[layer_counter], inputData);
        printf("Cuda %s Inputs:\n", iterator->name);
        LOG_FLOATS_3D(gpuInputs[layer_counter].raw_data, inputData->shape.width, inputData->shape.height, inputData->shape.depth);
#endif

#if 0
        printf("Ref PyTorch %s Outputs:\n", iterator->name);
        LOG_FLOATS_3D(refOutputs[layer_counter].raw_data, outputData->shape.width, outputData->shape.height, outputData->shape.depth);
        printf("Cuda %s Outputs:\n", iterator->name);
        LOG_FLOATS_3D(gpuOutputs[layer_counter].raw_data, outputData->shape.width, outputData->shape.height, outputData->shape.depth);
#endif

        iterator = iterator->top;
        layer_counter++;
    }
    // end of test loop
    //////////////////////////////////////////////////////////////////////////////////////////////////

    for (int i=nb_layers-1; i>=0; i--){
        IACLIB_FREE(refOutputs[i].raw_data);
        IACLIB_FREE(gpuOutputs[i].raw_data);
        IACLIB_FREE(refInputs[i].raw_data);
        IACLIB_FREE(gpuInputs[i].raw_data);
    }

    return rc;
}


int cuInferenceTest1() {
    printf(".................................................................................\n");
    LOGF("START %s\n", __FUNCTION__);
    int rc = IACLIB_SUCCESS;

    //////////////////////////////////////////////////////////////////////////////////////////////////
    // THIS IMAGE SHOULD COMES from outside the futur inference loop func
    
    // Init image/inputs buffer 
    DATA3D image;
    // To init things for inferencing we need to set:
    // - a pointer to the input image/buffer : image.raw_data
    // - and its shape : image.shape.x, image.shape.y, image.shape.z

    // In this test/exemple we use these helper funcs to:
    // - get the test-image-reference shape from a file
    char firstLayerName[] = "conv1";
    read_layer_input_shape_from_csv_file((int*)&(image.shape), 3, firstLayerName, csv_inputs_shape_path);
    // - get test-image-reference content from a file 
    IACLIB_INIT_DATA3D(image, image.shape.width, image.shape.height, image.shape.depth);
    read_layer_data3D_from_csv_file(&image, firstLayerName, csv_inputs_path); // image is/should be the 1st layer's input
    
    // Init CNN model structure then read the NN weights
    CNN* cnn = read_model_from_json_file(json_model_description_path, image.shape.width, image.shape.height, image.shape.depth, nb_classes);
    // display_cnn(cnn);
    read_weights(cnn, csv_model_parameters_path);

    // Init/setup everything needed for computing the inference on a CUDA device 
    cuInference_init(cnn, &image.shape, GPU_GRANULARITY);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    // Inference main processing
    // Once everything is initialized:
    // a real-case inference loop could goes here
    /* your loop */ {
        // cuUpdateInputData(&image);
        cuInference(cnn, &image);
        ;
    }
    //////////////////////////////////////////////////////////////////////////////////////////////////


    //////////////////////////////////////////////////////////////////////////////////////////////////
    // test and compare stuff
    testAndCompareInferenceResults(cnn);
    //////////////////////////////////////////////////////////////////////////////////////////////////


    //////////////////////////////////////////////////////////////////////////////////////////////////
    // clean all
    cuInference_clean(cnn);
    // clean CNN model and input data 
    free_model(cnn);
    IACLIB_FREE(image.raw_data);


    return rc;
}

















//////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////
// BENCHMARKS func goes here



int cuConvBenchmark() {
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
    CNN *cnn = read_model_from_json_file(json_model_description_path, inputs.shape.width, inputs.shape.height, inputs.shape.depth, nb_classes);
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
    read_layer_data3D_from_csv_file(&refOutputs, layerName, csv_ref_outputs_path);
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
    

    // set blockDim_x to auto configure block and grid sizes accordingly to process the inputs
    // cuSolveCudaGridBlockDim_flat(&convParams.cuBlockGridParams, &convParams.deviceOutput.shape, blockDim_x, CUKNL_WARP_SIZE);
    // cuSetCudaGridBlockDim(&convParams.cuBlockGridParams, &convParams.deviceOutput.shape, 1, 1);

    ////////////////////////////////////////////////////////////
    // processing loop can starts from here
    // update/upload inputs to GPU
    cuUpdateDeviceData(&convParams->deviceInput, &inputs, 1);
    LOG("CUDA cuConv2d_updateInputData done.");

    // conv processing
    cuConv2d(convParams);
    LOG("CUDA cuConv2d done.");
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
    IACLIB_FREE(refOutputs.raw_data);

    LOGF("END %s\n", __FUNCTION__);
    return rc;
}




/***************************************************************************************
 * 
 * 
 * 
 **************************************************************************************/
int main() {
    // convolution
    // cuConvTest1(); // Ok

    // cuConvTest2(); // Ko
    
    #ifdef DO_CPU_TEST
    cpuConvTest();
    #endif

    // pooling
    // cuPoolTest1();   // Ok


    // inference
    // cuInferenceTest1(); // Ok


    cuConvBenchmark();

    return 0;
}