#ifndef POOL_H
#define POOL_H

#include "tools.h"

#ifdef __cplusplus
extern "C" {
#endif

float pooling_max_raw(float *input, int in_w, int in_h, int in_c,
    int pool_size, int stride, int padding,
    int c, int pixel_idx, int out_w);

float pooling_avg_raw(float *input, int in_w, int in_h, int in_c,
    int pool_size, int stride, int padding,
    int c, int pixel_idx, int out_w);

float pooling_min_raw(float *input, int in_w, int in_h, int in_c,
    int pool_size, int stride, int padding,
    int c, int pixel_idx, int out_w);

float pooling_avg_max_raw(float *input, int in_w, int in_h, int in_c,
    int pool_size, int stride, int padding,
    int c, int pixel_idx, int out_w, bool use_max);

bool pooling(Layer *pooling_layer, DATA3D *input_data, DATA3D *output_data);

#ifdef __cplusplus
}
#endif

#endif