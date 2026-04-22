#ifndef DEPTHWISE_CONV_H
#define DEPTHWISE_CONV_H

#include "tools.h"

#ifdef __cplusplus
extern "C" {
#endif

float depthwise_conv_raw(float *in_data, int in_w, int in_h,
                         float *out_data, int out_w, int out_h,
                         float *kern, int kern_w, int kern_h,
                         int in_c, int conv_idx, int channel);

bool depthwise_conv(Layer *conv_layer, DATA3D *input, DATA3D *output);

#ifdef __cplusplus
}
#endif

#endif // DEPTHWISE_CONV_H
