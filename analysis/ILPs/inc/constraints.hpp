#ifndef CONSTRAINTS_HPP
#define CONSTRAINTS_HPP

#include <ilcplex/ilocplex.h>
#include <iostream>
#include <vector>
#include "variables.hpp"

IloConstraintArray createNodeAssignmentConstraints(IloEnv env, BoolVarMatrix a, int numCores, int granularity);

IloConstraintArray createPixelAssignmentConstraints(IloEnv env, BoolVarMatrix a, BoolVarMatrix u, const nodeDataMap &node_map, int numCores, int pixels);
IloConstraintArray create3DPixelAssignmentConstraintsGlobal(IloEnv env, BoolVarMatrix a_conv , BoolVarMatrix a_pool, BoolVar3DMatrix u_3D, const nodeDataMap &node_map, int numCores, int pixels, int granularity);
IloConstraintArray create3DPixelAssignmentConstraints(IloEnv env, BoolMatrix a_previous, BoolVarMatrix a, BoolVar3DMatrix u_3D, const nodeDataMap &node_map, int numCores, int pixels, int granularity);

IloConstraintArray createCoalescedBlockConstraints(IloEnv env, BoolVarMatrix a, BoolVarMatrix u, BoolVarMatrix c, const nodeDataMap &node_map, PlatformParameters& params, int numCores, int pixels);
IloConstraintArray create3DCoalescedBlockConstraints(IloEnv env, BoolVarMatrix a, BoolVar3DMatrix u, BoolVar3DMatrix c, const nodeDataMap &node_map, PlatformParameters& params, int numCores, int pixels);

IloConstraintArray createTimeConstraints(IloEnv env, BoolVarMatrix a, BoolVarMatrix c, PlatformParameters& params, const nodeDataMap &node_map, int numCores, int deadline);
IloConstraintArray createTimeConstraintsGlobal(IloEnv env, const std::vector<GlobalVariablesLayers>& globalVariablesLayersVec, PlatformParameters& params, int numCores, int deadline, IloModel model);
IloConstraintArray createTimeConstraints3D(IloEnv env, BoolVarMatrix a, BoolVar3DMatrix c_3D, PlatformParameters& params, const nodeDataMap &node_map, int numCores, int deadline);

IloConstraintArray createMemoryConstraints3D(IloEnv env, BoolVarMatrix a, BoolVar3DMatrix c_3D, PlatformParameters& params, int numCores);
IloConstraintArray createMemoryConstraints(IloEnv env, BoolVarMatrix a, BoolVarMatrix c, PlatformParameters& params, int numCores);
IloConstraintArray createMemoryConstraintsGlobal(IloEnv env, const std::vector<GlobalVariablesLayers>& globalVariablesLayersVec, PlatformParameters& params, int numCores);

IloObjective createObjectiveFunctionCommunications(IloEnv env, BoolVarMatrix a, BoolVarMatrix u, BoolVarMatrix c, PlatformParameters& params, const nodeDataMap &node_map, int numCores);
void createObjectiveFunctionTime(IloEnv env, BoolVarMatrix a, BoolVarMatrix u, BoolVarMatrix c, PlatformParameters& params, const nodeDataMap &node_map, int numCores, IloModel model);
IloObjective createObjectiveFunctionCommunicationsGlobal(IloEnv env, BoolVarMatrix a_conv, BoolVarMatrix a_pool, BoolVarMatrix u, BoolVar3DMatrix u_3D, BoolVarMatrix c, BoolVar3DMatrix c_3D, PlatformParameters& params, const nodeDataMap &conv_node_map, const nodeDataMap &pool_node_map);
void createObjectiveFunctionCommunicationGlobal(IloEnv env, const std::vector<GlobalVariablesLayers>& globalVariablesLayersVec, int numCores, IloModel model);
void createObjectiveFunctionTime3D(IloEnv env, BoolVarMatrix a, BoolVar3DMatrix c_3D, PlatformParameters& params, const nodeDataMap &node_map, int numCores, IloModel model);

#endif // CONSTRAINTS_HPP
