#ifndef DISTR_OPT_MINEX_HPP
#define DISTR_OPT_MINEX_HPP

#include <ilcplex/ilocplex.h>
#include "variables.hpp"
#include "../inc/common_variables.hpp"
#include "constraints.hpp"
#include "../inc/node.hpp"
#include "../inc/common_variables.hpp"
#include "../inc/node_creation.hpp"
#include "../inc/platform.hpp"
#include "data.h"
#include "tools.h"
#include "../inc/opt_status.hpp"

std::tuple<Status, int, int, VariablesHiddenLayers> optimizerMinExTimeRAMtoSPRAM(PlatformParameters& params, DATA3D *input, const std::vector<Node>& node_list, int timeout, int granularity, VariablesHiddenLayers variablesUpdate);
std::tuple<Status, int, int, VariablesHiddenLayers> optimizerMinExTimeSPRAMtoSPRAM(PlatformParameters& params, DATA3D *input, const std::vector<Node>& node_list, int timeout, int granularity, VariablesHiddenLayers variablesUpdate);
std::tuple<Status, int, int, VariablesHiddenLayers> optimizerDeadline(PlatformParameters& params, DATA3D *input, const std::vector<Node>& node_list, int convExecutionTime, const int deadline, int timeout, int granularity, VariablesHiddenLayers variablesUpdate);
OptimisationResult distributedOptimisationMinExTime(CNN *cnn, PlatformParameters& params, DATA3D *input, const int deadline, const int timeoutSeconds, int granularity);

#endif // DISTR_OPT_MINEX_HPP
