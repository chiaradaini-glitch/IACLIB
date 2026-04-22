#ifndef COMMON_VARIABLES_HPP
#define COMMON_VARIABLES_HPP

#include <map>
#include <vector>
#include "translator.hpp"
#include <unordered_set>
#include <tuple>

typedef std::vector<std::vector<bool>> BoolMatrix;
typedef std::vector<std::vector<std::vector<bool>>> Bool3DMatrix;

typedef struct
{
    bool is3D;
    BoolMatrix a;
    BoolMatrix u;
    BoolMatrix c;
    Bool3DMatrix u_3D;
    Bool3DMatrix c_3D;
    nodeDataMap node_map;
    Layer *layer;
} VariablesHiddenLayers;

#endif