#ifndef DISTR_OPT_INTERDEADLINE_HPP
#define DISTR_OPT_INTERDEADLINE_HPP

#include <ilcplex/ilocplex.h>
#include "variables.hpp"
#include "constraints.hpp"
#include "../inc/node.hpp"
#include "../inc/node_creation.hpp"
#include "../inc/platform.hpp"
#include "data.h"
#include "tools.h"
#include "../inc/opt_status.hpp"

std::tuple<Status, int, int> optimizerInterDeadline(PlatformParameters& params, DATA3D *input, const std::vector<Node>& node_list, int intermediate_deadline, int timeout, int granularity);
OptimisationResult distributedOptimisationInterDeadline(CNN *cnn, PlatformParameters& params, DATA3D *image, const int global_deadline, const int timeoutSeconds, int granularity);

#endif // DISTR_OPT_INTERDEADLINE

