#include "../inc/platform.hpp"
#include "data.h"
#include "tools.h"
#include <algorithm>
#include <iostream>
#include <vector>
#include "../inc/pool_metrics.hpp"
#include "../inc/node.hpp"

void calculatePoolMetrics(Node& node, PlatformParameters& params) 
{
    node.computation_cost = calculatePoolComputationTime(node, params);
    node.memory_size = calculatePoolMemorySize(node, params);
    node.memory_cost = calculatePoolMemoryCost(node, params, node.memory_size);
    // node.pixels = calculatePoolInputIdx(node);
}

int calculatePoolComputationTime(Node& node, PlatformParameters& params)
{
    int comp = node.getOperationCount(COMPARAISON);
    int computation_cost = comp * params.cost_comp_op;
    return computation_cost;
}

int calculatePoolMemorySize(Node& node, PlatformParameters& params) 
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

int calculatePoolMemoryCost(Node& node, PlatformParameters& params, int memory_size) 
{
    int memory_cost = ((memory_size / params.copy_size) + 1) * params.copy_cost;
    return memory_cost + params.cost_mem_op * node.getMemCopyCount();
}

std::vector<int> calculatePoolInputIdx(Node& node)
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

int calculatePoolSIndex(int output_idx, DATA3D* input, int stride, DATA3D* output, int memcopy, int channel)
{
    int h = output_idx / output->shape.width; // Output row
    int w = output_idx % output->shape.width; // Output column
    int s_index = 
        (channel * input->shape.width * input->shape.height) + // Channel offset
        (h * stride * input->shape.width) +                   // Row offset in the input
        (memcopy * input->shape.width) +                      // Memory copy offset
        (w * stride);                                         // Column offset in the input
    return s_index;
}


int calculatePoolFIndex(int output_idx, DATA3D* input, int stride, int pool_width, DATA3D* output, int memcopy, int channel)
{
    int h = output_idx / output->shape.width; // Output row
    int w = output_idx % output->shape.width; // Output column
    int f_index = 
        (channel * input->shape.width * input->shape.height) + // Channel offset
        (h * stride * input->shape.width) +                   // Row offset in the input
        (memcopy * input->shape.width) +                      // Memory copy offset
        (w * stride) +                                        // Column offset in the input
        (pool_width - 1);                                     // Pooling width offset
    return f_index;
}
