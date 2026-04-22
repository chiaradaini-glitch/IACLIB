#include "../inc/node.hpp"
#include "../inc/platform.hpp"
#include "../inc/node_creation.hpp"
#include "../inc/conv_metrics.hpp"
#include "../inc/pool_metrics.hpp"
#include "../inc/fc_metrics.hpp"
#include "data.h"
#include "tools.h"
#include <algorithm>
#include <iostream>

std::vector<Node> createNodes(DATA3D *input, Layer *iterator, PlatformParameters& params) {
    std::vector<Node> node_list;

    if (iterator->type == CONVOLUTION) {
        int output_height = iterator->data.shape.height;
        int output_width = iterator->data.shape.width;
        int output_depth = iterator->data.shape.depth;
        DATA3D output;
        initialize_DATA3D(&output, output_height, output_width, output_depth);

        int output_size = output_height * output_width * output_depth;
        for (int i = 0; i < output_size; ++i) {
            Node newNode(i);
            newNode.setOperationCount(MULTIPLICATION, iterator->params.kernels.shape.width * iterator->params.kernels.shape.height);
            newNode.setOperationCount(ADDITION, (iterator->params.kernels.shape.width * iterator->params.kernels.shape.height - 1) + (input->shape.depth - 1)); // (input->shape.depth - 1) is for when there are more output channels 
            for (int channel = 0; channel < input->shape.depth; ++channel) {
                for (int j = 0; j < iterator->params.kernels.shape.height; ++j) {
                    int s_index = calculateConvSIndex(i, input, iterator->params.kernels.stride, &output, j, 0);
                    int f_index = calculateConvFIndex(i, input, iterator->params.kernels.stride, iterator->params.kernels.shape.width, &output, j, channel);
                    for (int pixel = s_index; pixel <= f_index; ++pixel) {
                        newNode.pixels.push_back(pixel);
                    }
                }
            }
            calculateConvMetrics(newNode, params);
            node_list.push_back(newNode);
        }

        // Free the memory allocated for output
        free_DATA3D(&output);

    } else if (iterator->type == POOLING) {  // Pooling case
        int output_height = iterator->data.shape.height;
        int output_width = iterator->data.shape.width;
        int output_depth = iterator->data.shape.depth;
        DATA3D output;
        initialize_DATA3D(&output, output_height, output_width, output_depth);

        int output_size = output_height * output_width * output_depth;
        for (int i = 0; i < output_size; ++i) {
            Node newNode(i);
            newNode.setOperationCount(COMPARAISON, (iterator->params.kernels.shape.width * iterator->params.kernels.shape.height)-1);
            for (int channel = 0; channel < input->shape.depth; ++channel) {
                for (int j = 0; j < iterator->params.kernels.shape.height; ++j) {
                    int s_index = calculatePoolSIndex(i, input, iterator->params.kernels.stride, &output, j, 0);
                    int f_index = calculatePoolFIndex(i, input, iterator->params.kernels.stride, iterator->params.kernels.shape.width, &output, j, channel);
                    for (int pixel = s_index; pixel <= f_index; ++pixel) {
                        newNode.pixels.push_back(pixel);
                    }
                }
            }
            calculatePoolMetrics(newNode, params);
            node_list.push_back(newNode);
        }

        // Free the memory allocated for output
        free_DATA3D(&output);

        } else if (iterator->type == FC) {  // Fully Connected Layer
            int input_size = input->shape.height * input->shape.width * input->shape.depth;
            int output_size = iterator->params.fc.shape.length;

            for (int i = 0; i < output_size; ++i) {
                Node newNode(i);
                newNode.setOperationCount(MULTIPLICATION, input_size);
                newNode.setOperationCount(ADDITION, input_size - 1);
                MemCopy memCopy(i + 1, 0, 0, MM_TO_SM);
                memCopy.setSIndex(0);
                memCopy.setFIndex(input_size);
                newNode.addMemCpy(memCopy);
                calculateFCMetrics(newNode, params);
                node_list.push_back(newNode);
            }

        } else {  // Unknown layer type
            std::cerr << "Error: Unknown layer type encountered." << std::endl;
        }
    return node_list;
}

std::vector<Node> createNodesGranularity(DATA3D *input, Layer *iterator, PlatformParameters& params, int granularity) 
{
    std::vector<Node> node_list;
    int nodeIdx = 0;
    if (iterator->type == CONVOLUTION) {
        int output_height = iterator->data.shape.height;
        int output_width = iterator->data.shape.width;
        int output_depth = iterator->data.shape.depth;
        DATA3D output;
        initialize_DATA3D(&output, output_height, output_width, output_depth);

        int output_size = output_height * output_width * output_depth;

        for (int i = 0; i < output_size; i += granularity) {
            Node newNode(nodeIdx);
            int operations_in_granularity = std::min(granularity, output_size - i);  // Handle the case where the last batch is smaller than granularity
            newNode.setOperationCount(MULTIPLICATION, operations_in_granularity * iterator->params.kernels.shape.width * iterator->params.kernels.shape.height);
            newNode.setOperationCount(ADDITION, operations_in_granularity * ((iterator->params.kernels.shape.width * iterator->params.kernels.shape.height - 1) + (input->shape.depth - 1)));
            
            for (int channel = 0; channel < input->shape.depth; ++channel) {
                for (int j = 0; j < iterator->params.kernels.shape.height; ++j) {
                        MemCopy memCopy(j + 1, 0, 0, MM_TO_SM);
                        int s_index = calculateConvSIndex(i, input, iterator->params.kernels.stride, &output, j, 0);
                        int f_index = calculateConvFIndex(i + granularity - 1, input, iterator->params.kernels.stride, iterator->params.kernels.shape.width, &output, j, channel);
                        if (s_index < 0 || f_index < 0) {
                            std::cerr << "Error: Negative index calculated for node " << nodeIdx << " in CONVOLUTION" << std::endl;
                        }
                        memCopy.setSIndex(s_index);
                        memCopy.setFIndex(f_index);
                        newNode.addMemCpy(memCopy);
                }
            }
            calculateConvMetrics(newNode, params);
            node_list.push_back(newNode);
            nodeIdx++;  // Increment node index
        }

        free_DATA3D(&output);

    } else {  // Pooling case
        int output_height = iterator->data.shape.height;
        int output_width = iterator->data.shape.width;
        int output_depth = iterator->data.shape.depth;
        DATA3D output;
        initialize_DATA3D(&output, output_height, output_width, output_depth);

        int output_size = output_height * output_width * output_depth;

        for (int i = 0; i < output_size; i += granularity) {
            Node newNode(nodeIdx);
            int operations_in_granularity = std::min(granularity, output_size - i);
            newNode.setOperationCount(COMPARAISON, operations_in_granularity * (iterator->params.kernels.shape.width * iterator->params.kernels.shape.height - 1));
            
            for (int channel = 0; channel < input->shape.depth; ++channel) {
                for (int j = 0; j < iterator->params.kernels.shape.height; ++j) {
                        MemCopy memCopy(j + 1, 0, 0, MM_TO_SM);
                        int s_index = calculatePoolSIndex(i, input, iterator->params.kernels.stride, &output, j, 0);
                        int f_index = calculatePoolFIndex(i + granularity - 1, input, iterator->params.kernels.stride, iterator->params.kernels.shape.width, &output, j, channel);
                        if (s_index < 0 || f_index < 0) {
                            std::cerr << "Error: Negative index calculated for node " << nodeIdx << " in POOLING" << std::endl;
                        }
                        memCopy.setSIndex(s_index);
                        memCopy.setFIndex(f_index);
                        newNode.addMemCpy(memCopy);
                }
            }
            calculatePoolMetrics(newNode, params);
            node_list.push_back(newNode);
            nodeIdx++;  // Increment node index
        }

        free_DATA3D(&output);
    }

    return node_list;
}

std::vector<Node> createNodesRows(DATA3D *input, Layer *iterator, PlatformParameters& params) 
{
    std::vector<Node> node_list;
    int nodeIdx = 0;

    int output_height = ((input->shape.height + 2 * iterator->params.kernels.padding - iterator->params.kernels.shape.height) / iterator->params.kernels.stride) + 1;
    int output_width = ((input->shape.width + 2 * iterator->params.kernels.padding - iterator->params.kernels.shape.height) / iterator->params.kernels.stride) + 1;
    int output_depth = iterator->data.shape.depth;

    // std::cout << "Layer output dimensions: " 
    //           << output_height << "x" 
    //           << output_width << "x" 
    //           << output_depth << std::endl;

    if (output_height <= 0 || output_width <= 0 || output_depth <= 0) {
        throw std::runtime_error(
            std::string("Invalid output dimensions calculated for layer '") + 
            iterator->name + 
            "': " + std::to_string(output_height) + "x" + 
            std::to_string(output_width) + "x" + 
            std::to_string(output_depth));
    }

    DATA3D output;
    initialize_DATA3D(&output, output_height, output_width, output_depth);

    if (iterator->type == CONVOLUTION) {
        for (int d = 0; d < output_depth; ++d) {
            for (int row = 0; row < output_height; ++row) {
                Node newNode(nodeIdx);
                int total_ops = output_width * iterator->params.kernels.shape.width * iterator->params.kernels.shape.height;
                newNode.setOperationCount(MULTIPLICATION, total_ops);
                newNode.setOperationCount(ADDITION, output_width * ((iterator->params.kernels.shape.width * iterator->params.kernels.shape.height - 1)));

                for (int channel = 0; channel < input->shape.depth; ++channel) {
                    for (int j = 0; j < iterator->params.kernels.shape.height; ++j) {
                        MemCopy memCopy(j + 1, 0, 0, MM_TO_SM);
                        int s_index = calculateConvSIndex(row * output_width, input, iterator->params.kernels.stride, &output, j, channel);
                        int f_index = s_index + input->shape.width - 1;
                        for (int pixel = s_index; pixel <= f_index; ++pixel) {
                            newNode.pixels.push_back(pixel);
                        }
                    }
                }
                for (int col = 0; col < output_width; ++col) {
                    int op_index = d * output_height * output_width + row * output_width + col;
                    newNode.operation_indices.push_back(op_index);
                }
                calculateConvMetrics(newNode, params);
                node_list.push_back(newNode);
                nodeIdx++;
            }
        }
    } else if (iterator->type == POOLING) {
        for (int d = 0; d < output_depth; ++d) {
            for (int row = 0; row < output_height; ++row) {
                Node newNode(nodeIdx);
                int total_ops = output_width * (iterator->params.kernels.shape.width * iterator->params.kernels.shape.height - 1);
                newNode.setOperationCount(COMPARAISON, total_ops);

                for (int channel = 0; channel < input->shape.depth; ++channel) {
                    for (int j = 0; j < iterator->params.kernels.shape.height; ++j) {
                        MemCopy memCopy(j + 1, 0, 0, MM_TO_SM);
                        int s_index = calculatePoolSIndex(row * output_width, input, iterator->params.kernels.stride, &output, j, d);
                        int f_index = s_index + input->shape.width - 1;
                        for (int pixel = s_index; pixel <= f_index; ++pixel) {
                            newNode.pixels.push_back(pixel);
                        }
                    }
                }
                for (int col = 0; col < output_width; ++col) {
                    int op_index = d * output_height * output_width + row * output_width + col;
                    newNode.operation_indices.push_back(op_index);
                }
                calculatePoolMetrics(newNode, params);
                node_list.push_back(newNode);
                nodeIdx++;
            }
        }
    } else if (iterator->type == FC) {
        // For FC layer, create one node per output neuron
        int input_size = input->shape.height * input->shape.width * input->shape.depth;
        int output_size = iterator->data.shape.depth;

        for (int i = 0; i < output_size; ++i) {
            Node newNode(nodeIdx);
            newNode.setOperationCount(MULTIPLICATION, input_size);
            newNode.setOperationCount(ADDITION, input_size - 1);

            // One memory copy operation: entire input vector
            MemCopy memCopy(0, 0, 0, MM_TO_SM);
            memCopy.setSIndex(0);
            memCopy.setFIndex(input_size - 1);
            newNode.addMemCpy(memCopy);
            newNode.operation_indices.push_back(i);

            calculateFCMetrics(newNode, params);
            node_list.push_back(newNode);
            nodeIdx++;
        }
    }

    free_DATA3D(&output);
    return node_list;
}

DATA3D* resizeInputForLayer(DATA3D *input, Layer *layer) {
    int kernel_height = layer->params.kernels.shape.height;
    int kernel_width = layer->params.kernels.shape.width;
    int stride = layer->params.kernels.stride;

    int input_height = input->shape.height;
    int input_width = input->shape.width;

    // Calculate required padded dimensions
    int padded_height = ((input_height - 1) / stride) * stride + kernel_height;
    int padded_width = ((input_width - 1) / stride) * stride + kernel_width;

    // std::cout << "Input height = " << input_height << ", Padded height = " << padded_height << std::endl;
    // std::cout << "Input width = " << input_width << ", Padded width = " << padded_width << std::endl;

    // If no padding is needed, return the original input
    if (padded_height == input_height && padded_width == input_width) {
        return input;
    }

    // Create a new padded DATA3D structure
    DATA3D *padded_input = new DATA3D;
    padded_input->shape.height = padded_height;
    padded_input->shape.width = padded_width;
    padded_input->shape.depth = input->shape.depth;

    int padded_size = padded_height * padded_width * input->shape.depth;
    padded_input->raw_data = new DATA_TYPE[padded_size]();

    // Copy data from the original input to the new padded input
    for (int d = 0; d < input->shape.depth; ++d) {
        for (int row = 0; row < padded_height; ++row) {
            for (int col = 0; col < padded_width; ++col) {
                int padded_idx = d * padded_height * padded_width + row * padded_width + col;
                if (row < input_height && col < input_width) {
                    int input_idx = d * input_height * input_width + row * input_width + col;
                    padded_input->raw_data[padded_idx] = input->raw_data[input_idx];
                } else {
                    // Zero-padding for extra rows and columns
                    padded_input->raw_data[padded_idx] = 0;
                }
            }
        }
    }

    return padded_input;
}