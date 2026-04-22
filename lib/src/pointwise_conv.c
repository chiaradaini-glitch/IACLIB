#include "../inc/pointwise_conv.h"
#include <stdio.h>

float pointwise_conv_raw(float *in_data, int in_w, int in_h, int in_c,
                         float *out_data, int out_w, int out_h,
                         float *kern, int out_c, int conv_idx) {
    int y = conv_idx / out_w;
    int x = conv_idx % out_w;

    for (int co = 0; co < out_c; ++co) {
        float sum = 0.0f;
        for (int ci = 0; ci < in_c; ++ci) {
            int input_idx = (ci * in_h + y) * in_w + x;
            int kernel_idx = co * in_c + ci; // 1x1 kernel weights
            sum += in_data[input_idx] * kern[kernel_idx];
        }
        out_data[co * out_h * out_w + conv_idx] = sum;
    }
    return 0; // Not used, but kept for symmetry
}

bool pointwise_conv(Layer *conv_layer, DATA3D *input, DATA3D *output) {
    if (conv_layer->type != POINTWISE) {
        fprintf(stderr, "Error: Layer is not a pointwise conv layer.\n");
        return false;
    }

    CNNKernels *params = &conv_layer->params.kernels;
    int in_w = input->shape.width, in_h = input->shape.height, in_c = input->shape.depth;
    int out_w = output->shape.width, out_h = output->shape.height, out_c = output->shape.depth;

    for (int idx = 0; idx < out_w * out_h; ++idx) {
        pointwise_conv_raw(input->raw_data, in_w, in_h, in_c,
                           output->raw_data, out_w, out_h,
                           params->values, out_c, idx);
    }

    // Add bias
    for (int co = 0; co < out_c; ++co) {
        float bias = params->bias[co];
        for (int i = 0; i < out_w * out_h; ++i) {
            output->raw_data[co * out_h * out_w + i] += bias;
        }
    }
    return true;
}
