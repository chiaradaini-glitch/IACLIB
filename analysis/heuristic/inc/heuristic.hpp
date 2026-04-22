#ifndef HEURISTIC_HPP
#define HEURISTIC_HPP

#include "variables.hpp"
#include "../inc/node.hpp"
#include "../inc/node_creation.hpp"
#include "../inc/translator.hpp"
#include "../inc/platform.hpp"
#include "data.h"
#include "tools.h"
#include "../inc/opt_status.hpp"
#include <chrono>
#include <unordered_map>
#include "partitioning.hpp"

std::vector<Partition> heuristicPartitioning(CNN *cnn, PlatformParameters& params, DATA3D *image, int numVerPartitions, int numHorPartitions);

#endif