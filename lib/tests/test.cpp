#include <stdio.h>
#include <stdlib.h>
#include <iostream>
#include <iomanip>

#include "../inc/tools.h"
#include "../inc/data.h"
#include "mnist_dataset/read_mnist.hpp"
#include "../inc/inference.h"

char images_path[] = "./model/MNIST/t10k-images-idx3-ubyte.gz";
char labels_path[] = "./model/MNIST/t10k-labels-idx1-ubyte.gz";
char model_path[] = "./model/TEST/model_cnn.dat";
char model_parameters_path[] = "./model/TEST/model_parameters_test.csv";
char conv1[] = "conv1";

int main() {

    DATA3D matrix;
    matrix.shape.width = 4;
    matrix.shape.height = 4;
    matrix.shape.depth = 1;
    initialize_DATA3D(&matrix, matrix.shape.height, matrix.shape.width, matrix.shape.depth);
    for (int i = 0; i < matrix.shape.width * matrix.shape.height * matrix.shape.depth; ++i) {
        matrix.raw_data[i] = i; // assign float values
    }

    // Printing matrix
    printf("Matrix:\n");
    for (int i = 0; i < matrix.shape.height; ++i) {
        for (int j = 0; j < matrix.shape.width; ++j) {
            printf("%.1f ", matrix.raw_data[i * matrix.shape.width + j]); // %.1f for printing one decimal point
        }
        printf("\n");
    }

    int nb_classes = 2;

    CNN *cnn = read_model(model_path, matrix.shape.height, matrix.shape.width, matrix.shape.depth, nb_classes);
    Layer *conv_layer = find_layer(cnn, conv1);
    bool success = read_weights(cnn, model_parameters_path);

    DATA3D output;
    initialize_DATA3D(&output, conv_layer->data.shape.height, conv_layer->data.shape.width, conv_layer->data.shape.depth);
    int conv_output_size = conv_layer->data.shape.height*conv_layer->data.shape.width*conv_layer->data.shape.depth;
    printf("conv_ouput_size = %d\n", conv_output_size);

    conv(conv_layer, &matrix, &output);
    printf("Convolution Output:\n");
    for (int i = 0; i < conv_output_size; ++i) {
        printf("%f ", output.raw_data[i]);
    }
    printf("\n");   

    free(matrix.raw_data);

    return 0;
}