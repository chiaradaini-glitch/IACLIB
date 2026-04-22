#include "../inc/platform.hpp"
#include "data.h"
#include "tools.h"
#include <algorithm>
#include <iostream>
#include <vector>
#include "../inc/conv_metrics.hpp"
#include "../inc/node.hpp"

void calculateConvMetrics(Node& node, PlatformParameters& params) 
{
    node.computation_cost = calculateConvComputationTime(node, params);
    node.memory_size = calculateConvMemorySize(node, params);
    node.memory_cost = calculateConvMemoryCost(node, params, node.memory_size);
    // node.pixels = calculateConvInputIdx(node);
}

int calculateConvComputationTime(Node& node, PlatformParameters& params)
{
    int add = node.getOperationCount(ADDITION);
    int mult = node.getOperationCount(MULTIPLICATION);
    int computation_cost = add * params.cost_add_op + mult * params.cost_mul_op;
    return computation_cost;
}

int calculateConvMemorySize(Node& node, PlatformParameters& params) 
{
    const int size_of_element = sizeof(float);
    int memory_size = 0;
    std::vector<MemCopy>& mem_copies = node.getMemCopies();
    for (MemCopy& memCopy : mem_copies) {
        int memCopySize = (memCopy.getFIndex() - memCopy.getSIndex()) * size_of_element;
        memory_size += memCopySize;
    }
    return memory_size;
}

int calculateConvMemoryCost(Node& node, PlatformParameters& params, int memory_size) 
{
    int memory_cost = ((memory_size / params.copy_size) + 1) * params.copy_cost;
    return memory_cost + params.cost_mem_op * node.getMemCopyCount();
}

std::vector<int> calculateConvInputIdx(Node& node)
{
    std::vector<int> pixels;
    std::vector<MemCopy>& mem_copies = node.getMemCopies();
    for (MemCopy& memCopy : mem_copies) {
            int numPixel = memCopy.getFIndex() - memCopy.getSIndex();
            node.pixels.reserve(pixels.size() + numPixel);
            for (int pixel = memCopy.getSIndex(); pixel <= memCopy.getFIndex(); ++pixel) {
            pixels.push_back(pixel);
            }
        }
        return pixels;
}

int calculateConvSIndex(int output_idx, DATA3D* input, int stride, DATA3D* output, int memcopy, int channel)
{
    int h = output_idx / output->shape.width; // Output row
    int w = output_idx % output->shape.width; // Output column
    int s_index = 
        (channel * input->shape.width * input->shape.height) + // Channel offset
        ((h * stride) * input->shape.width) +                 // Row offset in the input
        (memcopy * input->shape.width) +                      // Memory copy offset
        (w * stride);                                         // Column offset in the input
    return s_index;
}


int calculateConvFIndex(int output_idx, DATA3D* input, int stride, int kernel_width, DATA3D* output, int memcopy, int channel)
{
    int h = output_idx / output->shape.width; // Output row
    int w = output_idx % output->shape.width; // Output column
    int f_index = 
        (channel * input->shape.width * input->shape.height) + // Channel offset
        ((h * stride) * input->shape.width) +                 // Row offset in the input
        (memcopy * input->shape.width) +                      // Memory copy offset
        (w * stride) +                                        // Column offset in the input
        (kernel_width - 1);                                   // Kernel width offset
    return f_index;
}
