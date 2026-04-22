#include <stdio.h>
#include <stdlib.h>

#include "../inc/tools.h"
#include "../inc/data.h"
#include "../inc/conv.h"
#include "../inc/activation.h"
#include "test_tools.h"


const char json_model_description_path[]= "../lib/model/TEST/test_cnn_model_desc.json";

const char csv_model_parameters_path[]  = "../lib/model/TEST/rng_ref_weights.csv";
const char csv_inputs_shape_path[]      = "../lib/model/TEST/rng_ref_inputs_shape.csv";
const char csv_inputs_path[]            = "../lib/model/TEST/rng_ref_inputs.csv";
const char csv_ref_outputs_path[]       = "../lib/model/TEST/rng_ref_outputs.csv";
// const int nb_classes = 2; // number of expected classes at final output of the inference.


/***************************************************************************************
 * 
 * 
 * 
 **************************************************************************************/
int cpuConvTest() {
    int rc = 1;
    // get inputs conf and init inputs buffer
    DATA3D inputs;
    read_ints_from_csv_file((int*)&(inputs.shape), 3, csv_inputs_shape_path);
    initialize_DATA3D(&inputs, inputs.shape.width, inputs.shape.height, inputs.shape.depth);

    CNN *cnn = read_model_from_json_file(json_model_description_path, inputs.shape.width, inputs.shape.height, inputs.shape.depth, nb_classes);
    bool success = read_weights(cnn, csv_model_parameters_path);
    // display_cnn(cnn);

    Layer* firstLayer = cnn->layers;

    int oWidth = firstLayer->data.shape.width;
    int oHeight = firstLayer->data.shape.height;
    int oDepth = firstLayer->data.shape.depth;

    // init output buffer
    DATA3D cpuOutputs;
    initialize_DATA3D(&cpuOutputs, oWidth, oHeight, oDepth);
    
    // load inputs
    read_data3D_from_csv_file(&inputs, csv_inputs_path);

    ////////////////////////////////////////////////////////////////////////////////////
    // do conv2d
    conv(firstLayer, &inputs, &cpuOutputs);
    apply_activation(&cpuOutputs, firstLayer->activation);
    ////////////////////////////////////////////////////////////////////////////////////


    // Load reference output data to compare
    DATA3D refOutputs;
    initialize_DATA3D(&refOutputs, oWidth, oHeight, oDepth);
    read_data3D_from_csv_file(&refOutputs, csv_ref_outputs_path);

    printf("\n\n++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n");
    if (logComp2Buffs(refOutputs.raw_data, "PyTorch conv results" \
                , cpuOutputs.raw_data, "CPU conv results", oWidth * oHeight * oDepth * sizeof(DATA_TYPE)) == TEST_FAIL) {
        LOG_COMP_2_FLOATS(refOutputs.raw_data, "PyTorch conv results" \
                , cpuOutputs.raw_data, "CPU conv results", oWidth * oHeight * oDepth);
        ;
    }
    printf("\n++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n");
    return rc;
}

int main(){
    cpuConvTest();
}
