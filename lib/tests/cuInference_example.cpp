#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

#include "data.h"
#include "tools.cuh"
#include "inference.cuh"

// NB_OUTPUT_CLASSES
#define NB_OUTPUT_CLASSES 2
// GPU parameters
#define GPU_GRANULARITY 1   // when granularity is fixed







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


/*******************************************************************************
 * @brief 
 * IACLIB CUDA Inference example implementation
 *
*******************************************************************************/

int cuInferenceExample() {
    int rc = IACLIB_SUCCESS;

    // Init image/inputs buffer 
    // To init things for inferencing we need to set:
    // - a pointer to the input image/buffer : image.raw_data
    // - and its shape : image.shape.x, image.shape.y, image.shape.z

    // In this test/exemple we use these helper funcs to:
    // 1) get the test-image-reference shape from a file
    DATA3D image;
    char firstLayerName[] = "conv1";
    read_layer_input_shape_from_csv_file((int*)&(image.shape), 3, firstLayerName, csv_inputs_shape_path);

    // 2) get test-image-reference content from a file 
    IACLIB_INIT_DATA3D(image, image.shape.width, image.shape.height, image.shape.depth);
    read_layer_data3D_from_csv_file(&image, firstLayerName, csv_inputs_path); // image is/should be the 1st layer's input
    
    // Init CNN model structure then read the NN weights
    CNN* cnn = read_model_from_json_file(json_model_description_path, image.shape.width, image.shape.height, image.shape.depth, NB_OUTPUT_CLASSES);
    read_weights(cnn, csv_model_parameters_path);

    // Init/setup everything needed for computing the inference on a CUDA device 
    cuInference_init(cnn, &image.shape, GPU_GRANULARITY);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    // Inference main processing
    // Note: a real-case inference loop could be set there with an image update
    /* your loop */ {
        // cuUpdateInputData(&image);
        cuInference(cnn, &image);
    }
    //////////////////////////////////////////////////////////////////////////////////////////////////


    //////////////////////////////////////////////////////////////////////////////////////////////////
    // clean all
    cuInference_clean(cnn);
    // clean CNN model and input data 
    free_model(cnn);
    IACLIB_FREE(image.raw_data);


    return rc;
}





/***************************************************************************************
 * 
 **************************************************************************************/
int main() {

    cuInferenceExample(); // Ok

    return 0;
}