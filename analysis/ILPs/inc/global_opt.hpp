#ifndef GLOBAL_OPT_HPP
#define GLOBAL_OPT_HPP

#include <ilcplex/ilocplex.h>
#include "variables.hpp"
#include "constraints.hpp"
#include "../inc/node.hpp"
#include "../inc/node_creation.hpp"
#include "../inc/platform.hpp"
#include "data.h"
#include "tools.h"
#include "../inc/opt_status.hpp"

OptimisationResult globalOptimisation(CNN *cnn, PlatformParameters& params, DATA3D *image, const int deadline, const int timeoutSeconds, int granularity);

#endif // GLOBAL_OPT