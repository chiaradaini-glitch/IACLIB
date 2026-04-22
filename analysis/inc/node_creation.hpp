#ifndef NODE_CREATION_HPP
#define NODE_CREATION_HPP

#include "../inc/node.hpp"
#include "../inc/platform.hpp"
#include "data.h"
#include "tools.h"
#include <algorithm>
#include <iostream>

std::vector<Node> createNodes(DATA3D *input, Layer *iterator, PlatformParameters& params);
std::vector<Node> createNodesGranularity(DATA3D *input, Layer *iterator, PlatformParameters& params, int granularity);
std::vector<Node> createNodesRows(DATA3D *input, Layer *iterator, PlatformParameters& params);
DATA3D* resizeInputForLayer(DATA3D *input, Layer *layer);

#endif