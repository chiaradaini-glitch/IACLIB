#ifndef FC_METRICS_HPP
#define FC_METRICS_HPP

#include "../inc/platform.hpp"
#include "data.h"
#include "tools.h"
#include <algorithm>
#include <iostream>
#include <vector>
#include "../inc/node.hpp"

void calculateFCMetrics(Node& node, PlatformParameters& params);
int calculateFCComputationTime(Node& node, PlatformParameters& params);
int calculateFCMemorySize(Node& node, PlatformParameters& params);
int calculateFCMemoryCost(Node& node, PlatformParameters& params, int memory_size);
std::vector<int> calculateFCInputIdx(Node& node);

#endif