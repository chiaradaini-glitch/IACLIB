#include "catch2/catch_test_macros.hpp"
#include <iostream>

#include "conv.h"
#include "tools.h"
#include "data.h"

char model_path_test[] = "../model/TEST/model.dat";  // Path to the trained CNN model
char model_parameters_path_test[] = "../model/TEST/model_parameters_test.csv";  // Path to the CSV file containing model parameters
char conv1[] = "conv1";

TEST_CASE("Tiled convolution with no padding and stride 1", "[conv][tiling]") {
    // === Input: 4x4x1 ===
    DATA3D input;
    input.shape.width = 4;
    input.shape.height = 4;
    input.shape.depth = 1;
    int nb_classes = 2;
    initialize_DATA3D(&input, input.shape.height, input.shape.width, input.shape.depth);
    for (int i = 0; i < 16; ++i) input.raw_data[i] = (float)i;

    // === Load Model ===
    CNN *cnn = read_model(model_path_test, input.shape.width, input.shape.height, input.shape.depth, nb_classes);
    REQUIRE(read_weights(cnn, model_parameters_path_test));
    Layer *conv_layer = find_layer(cnn, conv1);
    CNNKernels *kernels = &conv_layer->params.kernels;

    int out_h = conv_layer->data.shape.height;
    int out_w = conv_layer->data.shape.width;
    int out_d = conv_layer->data.shape.depth;

    REQUIRE(out_h == 3);
    REQUIRE(out_w == 3);
    REQUIRE(out_d == 2);

    // === Allocate Output ===
    DATA3D full_output;
    initialize_DATA3D(&full_output, out_h, out_w, out_d);

    // === Row-by-row tiled convolution ===
    for (int out_row = 0; out_row < out_h; ++out_row) {
        int in_row_start = out_row;
        int rows_needed = kernels->shape.height;

        // Extract input patch
        DATA3D input_patch;
        initialize_DATA3D(&input_patch, rows_needed, input.shape.width, input.shape.depth);
        for (int r = 0; r < rows_needed; ++r) {
            for (int c = 0; c < input.shape.width; ++c) {
                input_patch.raw_data[r * input.shape.width + c] = input.raw_data[(in_row_start + r) * input.shape.width + c];
            }
        }

        // Convolve row
        DATA3D row_output;
        initialize_DATA3D(&row_output, 1, out_w, out_d);
        conv(conv_layer, &input_patch, &row_output);

        // Copy result to full output
        for (int d = 0; d < out_d; ++d)
            for (int c = 0; c < out_w; ++c)
                full_output.raw_data[d * out_h * out_w + out_row * out_w + c] = row_output.raw_data[d * out_w + c];

        free_DATA3D(&input_patch);
        free_DATA3D(&row_output);
    }

    // Check output shape
    REQUIRE(full_output.shape.height == out_h);
    REQUIRE(full_output.shape.width == out_w);
    REQUIRE(full_output.shape.depth == out_d);

    // Flattened expected output (channel-major order)
    std::vector<float> expected_values = {
        // Channel 0
        14.0, 26.0, 38.0,
        38.0, 50.0, 62.0,
        62.0, 74.0, 86.0,
        // Channel 1
        38.0, 82.0, 126.0,
        126.0, 170.0, 214.0,
        214.0, 258.0, 302.0
    };

    // Calculate size from shape
    size_t actual_size = full_output.shape.depth * full_output.shape.height * full_output.shape.width;
    REQUIRE(actual_size == expected_values.size());

    for (size_t i = 0; i < expected_values.size(); ++i) {
        float actual = full_output.raw_data[i];
        float expected = expected_values[i];
        float diff = std::abs(actual - expected);

        // std::cout << "Index " << i << ": Expected " << expected << ", got " << actual << ", diff = " << diff << "\n";

        REQUIRE(diff < 0.01);
    }

    free_DATA3D(&full_output);
}