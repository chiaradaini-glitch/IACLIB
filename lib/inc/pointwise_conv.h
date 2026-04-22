#ifndef POINTWISE_CONV_H
#define POINTWISE_CONV_H

#include "tools.h"

#ifdef __cplusplus
extern "C" {
#endif

float pointwise_conv_raw(float *in_data, int in_w, int in_h, int in_c,
                         float *out_data, int out_w, int out_h,
                         float *kern, int out_c, int conv_idx);

bool pointwise_conv(Layer *conv_layer, DATA3D *input, DATA3D *output);

#ifdef __cplusplus
}
#endif

#endif
