#ifndef ATOMIC_OPERATION_COUNT_HPP
#define ATOMIC_OPERATION_COUNT_HPP

#include "../inc/node.hpp"
#include "../inc/node_creation.hpp"
#include "../inc/platform.hpp"
#include "data.h"
#include "tools.h"

int countOperations (CNN *cnn);
int countMaxExTime (CNN *cnn, DATA3D *image, PlatformParameters& params);

#endif // ATOMIC_OPERATION_COUNT