#include "../inc/depthwise_conv.h"
#include <stdio.h>

float depthwise_conv_raw(float *in_data, int in_w, int in_h,
                         float *out_data, int out_w, int out_h,
                         float *kern, int kern_w, int kern_h,
                         int in_c, int conv_idx, int channel) {
    int yid = conv_idx / out_w;
    int xid = conv_idx % out_w;

    if (xid == 0 || xid == in_w - 1 || yid == 0 || yid == in_h - 1) {
        out_data[channel * out_w * out_h + conv_idx] = 0;
        return 0;
    }

    float sum = 0.0f;
    for (int ky = 0; ky < kern_h; ++ky) {
        for (int kx = 0; kx < kern_w; ++kx) {
            int ix = xid + kx - kern_w / 2;
            int iy = yid + ky - kern_h / 2;
            if (ix < 0 || iy < 0 || ix >= in_w || iy >= in_h) continue;

            int input_idx = (channel * in_h + iy) * in_w + ix;
            int kernel_idx = channel * kern_w * kern_h + ky * kern_w + kx;
            sum += in_data[input_idx] * kern[kernel_idx];
        }
    }

    out_data[channel * out_w * out_h + conv_idx] = sum;
    return sum;
}

bool depthwise_conv(Layer *conv_layer, DATA3D *input, DATA3D *output) {
    if (conv_layer->type != DEPTHWISE) {
        fprintf(stderr, "Error: Layer is not a depthwise conv layer.\n");
        return false;
    }

    CNNKernels *params = &conv_layer->params.kernels;
    int in_w = input->shape.width, in_h = input->shape.height, in_c = input->shape.depth;
    int out_w = output->shape.width, out_h = output->shape.height;

    for (int c = 0; c < in_c; ++c) {
        float bias = params->bias[c];
        for (int idx = 0; idx < out_w * out_h; ++idx) {
            float val = depthwise_conv_raw(input->raw_data, in_w, in_h,
                                           output->raw_data, out_w, out_h,
                                           params->values,
                                           params->shape.width, params->shape.height,
                                           in_c, idx, c);
            output->raw_data[c * out_h * out_w + idx] = val + bias;
        }
    }
    return true;
}
