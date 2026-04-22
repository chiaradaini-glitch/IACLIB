#ifndef DISTR_OPT_MINEX_HPP
#define DISTR_OPT_MINEX_HPP

#include <ilcplex/ilocplex.h>
#include "variables.hpp"
#include "constraints.hpp"
#include "../inc/node.hpp"
#include "../inc/node_creation.hpp"
#include "../inc/platform.hpp"
#include "data.h"
#include "tools.h"
#include "../inc/opt_status.hpp"
#include "constraints_batch.hpp"

std::tuple<Status, int, int, VariablesHiddenLayers> optimizerMinExTimeRAMtoSPRAM_batch(PlatformParameters& params, DATA3D *input, const std::vector<Node>& node_list, int timeout, VariablesHiddenLayers variablesUpdate, std::vector<ImageBatch> batches, int deadline);
std::tuple<Status, int, int, VariablesHiddenLayers> optimizerMinExTimeSPRAMtoSPRAM_batch(PlatformParameters& params, DATA3D *input, const std::vector<Node>& node_list, int timeout, VariablesHiddenLayers variables_previous, std::vector<ImageBatch> batches);
std::tuple<Status, int, int, VariablesHiddenLayers> optimizerDeadline_batch(PlatformParameters& params, DATA3D *input, const std::vector<Node>& node_list, int convExecutionTime, const int global_deadline, int timeout, VariablesHiddenLayers variables_previous, std::vector<ImageBatch> batches);
OptimisationResult distributedOptimisationMinExTime_batch(CNN *cnn, PlatformParameters& params, DATA3D *input, const int deadline, const int timeoutSeconds, int granularity);

#endif // DISTR_OPT_MINEX_HPP
