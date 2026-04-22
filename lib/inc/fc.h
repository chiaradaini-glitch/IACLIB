#ifndef FC_H
#define FC_H

#include "tools.h"

#ifdef __cplusplus
extern "C" {
#endif

float fc_raw(float *input, float *weights, float bias, int input_size, int neuron_idx);
bool fc(Layer *fc_layer, DATA3D *input_data, DATA3D *output_data);

#ifdef __cplusplus
}
#endif

#endif