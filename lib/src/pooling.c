#include "../inc/pooling.h"
#include "../inc/tools.h"

#include <stdlib.h>
#include <stdio.h>
#include <math.h>

// bool pooling_max_raw(
//     float *input, float *output,
//     int in_w, int in_h, int in_c,
//     int out_w, int out_h, int out_c,
//     int pool_size, int stride, int padding)
// {
//     for (int c = 0; c < out_c; ++c) {
//         for (int h = 0; h < out_h; ++h) {
//             for (int w = 0; w < out_w; ++w) {
//                 float max_val = -INFINITY;

//                 for (int i = 0; i < pool_size; ++i) {
//                     for (int j = 0; j < pool_size; ++j) {
//                         int in_y = h * stride + i - padding;
//                         int in_x = w * stride + j - padding;

//                         if (in_y < 0 || in_y >= in_h || in_x < 0 || in_x >= in_w)
//                             continue;

//                         int input_idx = c * in_h * in_w + in_y * in_w + in_x;
//                         max_val = fmaxf(max_val, input[input_idx]);
//                     }
//                 }

//                 int output_idx = c * out_h * out_w + h * out_w + w;
//                 output[output_idx] = max_val;
//             }
//         }
//     }

//     return true;
// }

// bool pooling_avg_raw(
//     float *input, float *output,
//     int in_w, int in_h, int in_c,
//     int out_w, int out_h, int out_c,
//     int pool_size, int stride, int padding)
// {
//     for (int c = 0; c < out_c; ++c) {
//         for (int h = 0; h < out_h; ++h) {
//             for (int w = 0; w < out_w; ++w) {
//                 float sum = 0.0;
//                 int count = 0;

//                 for (int i = 0; i < pool_size; ++i) {
//                     for (int j = 0; j < pool_size; ++j) {
//                         int in_y = h * stride + i - padding;
//                         int in_x = w * stride + j - padding;

//                         if (in_y < 0 || in_y >= in_h || in_x < 0 || in_x >= in_w)
//                             continue;

//                         int input_idx = c * in_h * in_w + in_y * in_w + in_x;
//                         sum += input[input_idx];
//                         count++;
//                     }
//                 }

//                 int output_idx = c * out_h * out_w + h * out_w + w;
//                 output[output_idx] = count > 0 ? (sum / count) : 0.0f;
//             }
//         }
//     }

//     return true;
// }

// bool pooling_min_raw(
//     float *input, float *output,
//     int in_w, int in_h, int in_c,
//     int out_w, int out_h, int out_c,
//     int pool_size, int stride, int padding)
// {
//     for (int c = 0; c < out_c; ++c) {
//         for (int h = 0; h < out_h; ++h) {
//             for (int w = 0; w < out_w; ++w) {
//                 float min_val = INFINITY;

//                 for (int i = 0; i < pool_size; ++i) {
//                     for (int j = 0; j < pool_size; ++j) {
//                         int in_y = h * stride + i - padding;
//                         int in_x = w * stride + j - padding;

//                         if (in_y < 0 || in_y >= in_h || in_x < 0 || in_x >= in_w)
//                             continue;

//                         int input_idx = c * in_h * in_w + in_y * in_w + in_x;
//                         min_val = fminf(min_val, input[input_idx]);
//                     }
//                 }

//                 int output_idx = c * out_h * out_w + h * out_w + w;
//                 output[output_idx] = min_val;
//             }
//         }
//     }

//     return true;
// }

// bool pooling(Layer *pooling_layer, DATA3D *input_data, DATA3D *output_data) {
//     CNNPool *pooling_params = &(pooling_layer->params.pool);

//     int in_w = input_data->shape.width;
//     int in_h = input_data->shape.height;
//     int in_c = input_data->shape.depth;

//     int out_w = output_data->shape.width;
//     int out_h = output_data->shape.height;
//     int out_c = output_data->shape.depth;

//     int pool_size = pooling_params->shape.width;  // assuming square pooling
//     int stride = pooling_params->stride;
//     int padding = pooling_params->padding;

//     switch (pooling_params->type) {
//         case MAX:
//             return pooling_max_raw(input_data->raw_data, output_data->raw_data,
//                                    in_w, in_h, in_c, out_w, out_h, out_c,
//                                    pool_size, stride, padding);

//         case AVG:
//             return pooling_avg_raw(input_data->raw_data, output_data->raw_data,
//                                    in_w, in_h, in_c, out_w, out_h, out_c,
//                                    pool_size, stride, padding);

//         case MIN:
//             return pooling_min_raw(input_data->raw_data, output_data->raw_data,
//                                    in_w, in_h, in_c, out_w, out_h, out_c,
//                                    pool_size, stride, padding);

//         default:
//             // You can remove this check in generated code
//             fprintf(stderr, "Error: Unsupported pooling type.\n");
//             return false;
//     }
// }

float pooling_max_raw(float *input, int in_w, int in_h, int in_c,
    int pool_size, int stride, int padding,
    int c, int pixel_idx, int out_w) {

    int h = pixel_idx / out_w;
    int w = pixel_idx % out_w;
    float max_val = -INFINITY;

    for (int i = 0; i < pool_size; ++i) {
        for (int j = 0; j < pool_size; ++j) {
            int in_y = h * stride + i - padding;
            int in_x = w * stride + j - padding;

            if (in_y < 0 || in_y >= in_h || in_x < 0 || in_x >= in_w)
                continue;

            int input_idx = c * in_h * in_w + in_y * in_w + in_x;
            max_val = fmaxf(max_val, input[input_idx]);
        }
    }

    return max_val;
}

float pooling_avg_raw(float *input, int in_w, int in_h, int in_c,
    int pool_size, int stride, int padding,
    int c, int pixel_idx, int out_w) {

    int h = pixel_idx / out_w;
    int w = pixel_idx % out_w;
    float sum = 0.0;
    int count = 0;

    for (int i = 0; i < pool_size; ++i) {
        for (int j = 0; j < pool_size; ++j) {
            int in_y = h * stride + i - padding;
            int in_x = w * stride + j - padding;

            if (in_y < 0 || in_y >= in_h || in_x < 0 || in_x >= in_w)
            continue;

            int input_idx = c * in_h * in_w + in_y * in_w + in_x;
            sum += input[input_idx];
            count++;
        }
    }

    return count > 0 ? sum / count : 0.0f;
}

float pooling_min_raw(float *input, int in_w, int in_h, int in_c,
    int pool_size, int stride, int padding,
    int c, int pixel_idx, int out_w) {

    int h = pixel_idx / out_w;
    int w = pixel_idx % out_w;
    float min_val = INFINITY;

    for (int i = 0; i < pool_size; ++i) {
        for (int j = 0; j < pool_size; ++j) {
            int in_y = h * stride + i - padding;
            int in_x = w * stride + j - padding;

            if (in_y < 0 || in_y >= in_h || in_x < 0 || in_x >= in_w)
            continue;

            int input_idx = c * in_h * in_w + in_y * in_w + in_x;
            min_val = fminf(min_val, input[input_idx]);
        }
    }

    return min_val;
}

float pooling_avg_max_raw(float *input, int in_w, int in_h, int in_c,
    int pool_size, int stride, int padding,
    int c, int pixel_idx, int out_w, bool use_max) {

    int h = pixel_idx / out_w;
    int w = pixel_idx % out_w;

    float value = use_max ? -INFINITY : 0.0f;
    int count = 0;

    for (int i = 0; i < pool_size; ++i) {
        for (int j = 0; j < pool_size; ++j) {
            int in_y = h * stride + i - padding;
            int in_x = w * stride + j - padding;

            if (in_y < 0 || in_y >= in_h || in_x < 0 || in_x >= in_w)
                continue;

            int input_idx = c * in_h * in_w + in_y * in_w + in_x;

            if (use_max) {
                value = fmaxf(value, input[input_idx]);
            } else {
                value += input[input_idx];
                count++;
            }
        }
    }

    if (!use_max) {
        value = (count > 0) ? value / count : 0.0f;
    }

    return value;
}

bool pooling(Layer *pooling_layer, DATA3D *input_data, DATA3D *output_data) {
    CNNPool *pooling_params = &(pooling_layer->params.pool);

    int in_w = input_data->shape.width;
    int in_h = input_data->shape.height;
    int in_c = input_data->shape.depth;

    int out_w = output_data->shape.width;
    int out_h = output_data->shape.height;
    int out_c = output_data->shape.depth;

    int pool_size = pooling_params->shape.width;  // assuming square pooling
    int stride = pooling_params->stride;
    int padding = pooling_params->padding;

    for (int c = 0; c < out_c; ++c) {
        for (int idx = 0; idx < out_w * out_h; ++idx) {
            float result = 0.0f;

            switch (pooling_params->type) {
                case MAX:
                    result = pooling_max_raw(input_data->raw_data, in_w, in_h, in_c,
                                               pool_size, stride, padding, c, idx, out_w);
                    break;

                case AVG:
                    result = pooling_avg_raw(input_data->raw_data, in_w, in_h, in_c,
                                               pool_size, stride, padding, c, idx, out_w);
                    break;

                case AVGMAXPOOLING:
                    {
                        float max_val = pooling_avg_max_raw(input_data->raw_data, in_w, in_h, in_c,
                                                             pool_size, stride, padding, c, idx, out_w, true);
                        float avg_val = pooling_avg_max_raw(input_data->raw_data, in_w, in_h, in_c,
                                                             pool_size, stride, padding, c, idx, out_w, false);
                        result = (max_val + avg_val) / 2.0f; // Combine max and average
                    }
                    break;
                case MIN:
                    result = pooling_min_raw(input_data->raw_data, in_w, in_h, in_c,
                                               pool_size, stride, padding, c, idx, out_w);
                    break;

                default:
                    fprintf(stderr, "Error: Unsupported pooling type.\n");
                    return false;
            }

            output_data->raw_data[c * out_w * out_h + idx] = result;
        }
    }

    return true;
}


