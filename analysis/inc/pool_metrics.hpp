#ifndef POOL_METRICS_HPP
#define POOL_METRICS_HPP

#include "../inc/platform.hpp"
#include "data.h"
#include "tools.h"
#include <algorithm>
#include <iostream>
#include <vector>
#include "../inc/node.hpp"

void calculatePoolMetrics(Node& node, PlatformParameters& params);
int calculatePoolComputationTime(Node& node, PlatformParameters& params);
int calculatePoolMemorySize(Node& node, PlatformParameters& params);
int calculatePoolMemoryCost(Node& node, PlatformParameters& params, int memory_size);
std::vector<int> calculatePoolInputIdx(Node& node);
int calculatePoolSIndex(int output_idx, DATA3D* input, int stride, DATA3D* output, int memcopy, int channel);
int calculatePoolFIndex(int output_idx, DATA3D* input, int stride, int kernel_width, DATA3D* output, int memcopy, int channel);

#endif