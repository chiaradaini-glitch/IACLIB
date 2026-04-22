#include "../inc/conv.h"
#include "../inc/tools.h"

#include <stdlib.h>
#include <stdio.h>

// bool conv_raw(
//     float *input,           // Input data pointer
//     float *output,          // Output data pointer
//     float *weights,         // Weights pointer
//     float *biases,          // Biases pointer
//     int in_w, int in_h, int in_c,      // Input width, height, channels
//     int out_w, int out_h, int out_c,   // Output width, height, channels
//     int kernel_size,        // Kernel size (assumed square)
//     int stride,             // Stride
//     int padding             // Padding
// ) {
//     for (int c_out = 0; c_out < out_c; ++c_out) {
//         for (int h = 0; h < out_h; ++h) {
//             for (int w = 0; w < out_w; ++w) {
//                 float sum = biases[c_out];

//                 for (int i = 0; i < kernel_size; ++i) {
//                     for (int j = 0; j < kernel_size; ++j) {
//                         int in_y = h * stride + i - padding;
//                         int in_x = w * stride + j - padding;

//                         if (in_y < 0 || in_y >= in_h || in_x < 0 || in_x >= in_w)
//                             continue;

//                         for (int c_in = 0; c_in < in_c; ++c_in) {
//                             int input_idx = c_in * in_h * in_w + in_y * in_w + in_x;
//                             int weight_idx = c_out * (kernel_size * kernel_size * in_c) +
//                                              i * kernel_size * in_c +
//                                              j * in_c +
//                                              c_in;

//                             sum += input[input_idx] * weights[weight_idx];
//                         }
//                     }
//                 }

//                 int output_idx = c_out * out_h * out_w + h * out_w + w;
//                 output[output_idx] = sum;
//             }
//         }
//     }

//     return true;
// }

// bool conv(Layer *conv_layer, DATA3D *input_data, DATA3D *output_data) {
//     if (conv_layer->type != CONVOLUTION) {
//         fprintf(stderr, "Error: Layer is not a convolution layer.\n");
//         return false;
//     }

//     CNNKernels *conv_params = &(conv_layer->params.kernels);

//     return conv_raw(
//         input_data->raw_data,
//         output_data->raw_data,
//         conv_params->values,
//         conv_params->bias,
//         input_data->shape.width,
//         input_data->shape.height,
//         input_data->shape.depth,
//         output_data->shape.width,
//         output_data->shape.height,
//         output_data->shape.depth,
//         conv_params->shape.width,
//         conv_params->stride,
//         conv_params->padding
//     );
// }

float conv_raw(float *in_data, int in_w, int in_h, float *out_data, int out_w, int out_h,
    float *kern, int kern_w, int kern_h, int conv_idx) {
    float sum = 0;

    int yid = conv_idx / in_w;
    int xid = conv_idx % in_w;

    // Skip borders
    if (xid == 0 || xid == in_w - 1 || yid == 0 || yid == in_h - 1) {
        out_data[conv_idx] = 0;
        return 0;
    }

    for (int ky = 0; ky < kern_h; ++ky) {
        for (int kx = 0; kx < kern_w; ++kx) {
            int ix = xid + kx - kern_w / 2;
            int iy = yid + ky - kern_h / 2;

            if (ix < 0 || iy < 0 || ix >= in_w || iy >= in_h) continue;

            int input_idx = iy * in_w + ix;
            int kernel_idx = ky * kern_w + kx;

            sum += in_data[input_idx] * kern[kernel_idx];
        }
    }

    out_data[conv_idx] = sum;
    return sum;
}

bool conv(Layer *conv_layer, DATA3D *input_data, DATA3D *output_data) {
    if (conv_layer->type != CONVOLUTION) {
        fprintf(stderr, "Error: Layer is not a convolution layer.\n");
        return false;
    }

    CNNKernels *conv_params = &(conv_layer->params.kernels);

    int in_w = input_data->shape.width;
    int in_h = input_data->shape.height;
    int in_c = input_data->shape.depth;

    int out_w = output_data->shape.width;
    int out_h = output_data->shape.height;
    int out_c = output_data->shape.depth;

    int kern_w = conv_params->shape.width;
    int kern_h = conv_params->shape.height;

    // Assuming 1-to-1 channel mapping, or adapt if needed
    for (int c_out = 0; c_out < out_c; ++c_out) {
        float *kernel = conv_params->values + c_out * kern_w * kern_h;
        float bias = conv_params->bias[c_out];

        for (int y = 0; y < out_h; ++y) {
            for (int x = 0; x < out_w; ++x) {
                int conv_idx = y * out_w + x;

                // Currently assumes 1 channel. For multiple channels, you need to sum over input channels.
                float val = conv_raw(
                    input_data->raw_data, in_w, in_h,
                    output_data->raw_data + c_out * out_w * out_h,
                    out_w, out_h,
                    kernel, kern_w, kern_h,
                    conv_idx
                );

                // Add bias manually if conv_raw doesn’t handle it
                output_data->raw_data[c_out * out_w * out_h + conv_idx] = val + bias;
            }
        }
    }

    return true;
}


