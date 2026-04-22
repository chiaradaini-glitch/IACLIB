#ifndef CONV_H
#define CONV_H

#include "tools.h"

#ifdef __cplusplus
extern "C" {
#endif

float conv_raw(float *in_data, int in_w, int in_h, float *out_data, int out_w, int out_h,
    float *kern, int kern_w, int kern_h, int conv_idx);
bool conv(Layer *conv_layer, DATA3D *input_data, DATA3D *output_data);

#ifdef __cplusplus
}
#endif

#endif