#ifndef OPT_STATUS_HPP
#define OPT_STATUS_HPP

#include <iostream>
#include <string>
#include "tools.h"
#include "common_variables.hpp"

typedef enum
{
    SUCCESS,
    TIMEOUT,
    CONFLICT,
    INFEASIBLE,
    UNKNOWN

} Status;

typedef struct
{
    Status status;
    Layer *layer;
    int executionTime;
    int c;
    std::vector<VariablesHiddenLayers> variablesLayersVec;
} OptimisationResult;

std::ostream &operator << (std::ostream& strm, Status status);
std::ostream &operator << (std::ostream& strm, OptimisationResult const& result);

#endif