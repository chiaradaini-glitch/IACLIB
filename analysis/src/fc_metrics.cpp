#include "../inc/fc_metrics.hpp"

void calculateFCMetrics(Node& node, PlatformParameters& params) 
{
    node.computation_cost = calculateFCComputationTime(node, params);
    node.memory_size = calculateFCMemorySize(node, params);
    node.memory_cost = calculateFCMemoryCost(node, params, node.memory_size);
    node.pixels = calculateFCInputIdx(node);
}

int calculateFCComputationTime(Node& node, PlatformParameters& params)
{
    int add = node.getOperationCount(ADDITION);
    int mult = node.getOperationCount(MULTIPLICATION);
    int computation_cost = add * params.cost_add_op + mult * params.cost_mul_op;
    return computation_cost;
}

int calculateFCMemorySize(Node& node, PlatformParameters& params) 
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

int calculateFCMemoryCost(Node& node, PlatformParameters& params, int memory_size) 
{
    int memory_cost = ((memory_size / params.copy_size) + 1) * params.copy_cost;
    return memory_cost + params.cost_mem_op * node.getMemCopyCount();
}

std::vector<int> calculateFCInputIdx(Node& node)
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