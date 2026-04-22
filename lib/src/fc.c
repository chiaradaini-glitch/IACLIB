#include "../inc/fc.h"
#include "../inc/tools.h"

#include <stdlib.h>
#include <stdio.h>

// bool fc_raw(
//     float *input,
//     float *output,
//     float *weights,
//     float *biases,
//     int input_size,
//     int num_neurons
// ) {
//     for (int neuron_idx = 0; neuron_idx < num_neurons; ++neuron_idx) {
//         float sum = 0.0f;

//         for (int input_idx = 0; input_idx < input_size; ++input_idx) {
//             sum += input[input_idx] * weights[neuron_idx * input_size + input_idx];
//         }

//         sum += biases[neuron_idx];
//         output[neuron_idx] = sum;
//     }

//     return true;
// }

// bool fc(Layer *fc_layer, DATA3D *input_data, DATA3D *output_data) {
//     if (fc_layer->type != FC) {
//         fprintf(stderr, "Error: Layer is not a fully connected (FC) layer.\n");
//         return false;
//     }

//     CNNFc *fc_params = &(fc_layer->params.fc);

//     int num_neurons = fc_params->shape.length;
//     int input_size = layer_data_size(fc_layer->bottom);

//     return fc_raw(
//         input_data->raw_data,
//         output_data->raw_data,
//         fc_params->values,
//         fc_params->bias,
//         input_size,
//         num_neurons
//     );
// }

float fc_raw(float *input, float *weights, float bias, int input_size, int neuron_idx) {
    float sum = 0.0f;
    for (int input_idx = 0; input_idx < input_size; ++input_idx) {
        sum += input[input_idx] * weights[neuron_idx * input_size + input_idx];
    }
    return sum + bias;
}

bool fc(Layer *fc_layer, DATA3D *input_data, DATA3D *output_data) {
    if (fc_layer->type != FC) {
        fprintf(stderr, "Error: Layer is not a fully connected (FC) layer.\n");
        return false;
    }

    CNNFc *fc_params = &(fc_layer->params.fc);

    int num_neurons = fc_params->shape.length;
    int input_size = layer_data_size(fc_layer->bottom);

    float *input = input_data->raw_data;
    float *output = output_data->raw_data;
    float *weights = fc_params->values;
    float *biases = fc_params->bias;

    for (int neuron_idx = 0; neuron_idx < num_neurons; ++neuron_idx) {
        output[neuron_idx] = fc_neuron(input, weights, biases[neuron_idx], input_size, neuron_idx);
    }

    return true;
}

