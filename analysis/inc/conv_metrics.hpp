#ifndef CONV_METRICS_HPP
#define CONV_METRICS_HPP

#include "../inc/platform.hpp"
#include "data.h"
#include "tools.h"
#include <algorithm>
#include <iostream>
#include <vector>
#include "../inc/node.hpp"

void calculateConvMetrics(Node& node, PlatformParameters& params);
int calculateConvComputationTime(Node& node, PlatformParameters& params);
int calculateConvMemorySize(Node& node, PlatformParameters& params);
int calculateConvMemoryCost(Node& node, PlatformParameters& params, int memory_size);
std::vector<int> calculateConvInputIdx(Node& node);
int calculateConvSIndex(int output_idx, DATA3D* input, int stride, DATA3D* output, int memcopy, int channel);
int calculateConvFIndex(int output_idx, DATA3D* input, int stride, int kernel_width, DATA3D* output, int memcopy, int channel);

#endif