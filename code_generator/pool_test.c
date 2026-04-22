#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>

bool pooling_max_raw(
    float *input,
    float *output,
    int in_w, int in_h, int in_c,
    int out_w, int out_h, int out_c,
    int pool_size,
    int stride,
    int padding
) {
    for (int c = 0; c < out_c; ++c) {
        for (int h = 0; h < out_h; ++h) {
            for (int w = 0; w < out_w; ++w) {
                float result = -__FLT_MAX__;
                for (int i = 0; i < pool_size; ++i) {
                    for (int j = 0; j < pool_size; ++j) {
                        int in_y = h * stride + i - padding;
                        int in_x = w * stride + j - padding;

                        if (in_y < 0 || in_y >= in_h || in_x < 0 || in_x >= in_w)
                            continue;

                        int input_idx = c * in_h * in_w + in_y * in_w + in_x;
                        result = (input[input_idx] > result) ? input[input_idx] : result;
                    }
                }

                int output_idx = c * out_h * out_w + h * out_w + w;
                output[output_idx] = result;
            }
        }
    }

    return true;
}

int main() {
    const int in_w = 4, in_h = 4, in_c = 1;
    const int pool_size = 2, stride = 2, padding = 0;
    const int out_w = (in_w - pool_size + 2 * padding) / stride + 1;
    const int out_h = (in_h - pool_size + 2 * padding) / stride + 1;
    const int out_c = in_c;

    float input[in_w * in_h * in_c];
    float output[out_w * out_h * out_c];

    for (int i = 0; i < in_w * in_h * in_c; ++i) {
        input[i] = (float)(i + 1);  // Fills from 1.0 to 16.0
    }

    pooling_max_raw(
        input, output,
        in_w, in_h, in_c,
        out_w, out_h, out_c,
        pool_size, stride, padding
    );

    return 0;
}