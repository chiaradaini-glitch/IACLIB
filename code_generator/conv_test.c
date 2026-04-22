#include <stdio.h>
#include <stdbool.h>
#include <stdlib.h>

bool conv_raw(
    float *input,
    float *output,
    float *weights,
    float *biases,
    int in_w, int in_h, int in_c,
    int out_w, int out_h, int out_c,
    int kernel_size,
    int stride,
    int padding
) {
    for (int c_out = 0; c_out < out_c; ++c_out) {
        for (int h = 0; h < out_h; ++h) {
            for (int w = 0; w < out_w; ++w) {
                float sum = biases[c_out];

                for (int i = 0; i < kernel_size; ++i) {
                    for (int j = 0; j < kernel_size; ++j) {
                        int in_y = h * stride + i - padding;
                        int in_x = w * stride + j - padding;

                        if (in_y < 0 || in_y >= in_h || in_x < 0 || in_x >= in_w)
                            continue;

                        for (int c_in = 0; c_in < in_c; ++c_in) {
                            int input_idx = c_in * in_h * in_w + in_y * in_w + in_x;
                            int weight_idx = c_out * (kernel_size * kernel_size * in_c) +
                                             i * kernel_size * in_c +
                                             j * in_c +
                                             c_in;

                            sum += input[input_idx] * weights[weight_idx];
                        }
                    }
                }

                int output_idx = c_out * out_h * out_w + h * out_w + w;
                output[output_idx] = sum;
            }
        }
    }

    return true;
}

int main() {
    const int in_w = 4, in_h = 4, in_c = 1;
    const int kernel_size = 3, stride = 1, padding = 0;
    const int out_w = (in_w - kernel_size + 2 * padding) / stride + 1;
    const int out_h = (in_h - kernel_size + 2 * padding) / stride + 1;
    const int out_c = 1;

    float input[in_w * in_h * in_c];
    float output[out_w * out_h * out_c];
    float weights[kernel_size * kernel_size * in_c * out_c];
    float biases[out_c];

    for (int i = 0; i < in_w * in_h * in_c; ++i)
        input[i] = i + 1;

    for (int i = 0; i < kernel_size * kernel_size * in_c * out_c; ++i)
        weights[i] = 1.0f;

    for (int i = 0; i < out_c; ++i)
        biases[i] = 0.0f;

    conv_raw(input, output, weights, biases, in_w, in_h, in_c,
             out_w, out_h, out_c, kernel_size, stride, padding);


    return 0;
}
