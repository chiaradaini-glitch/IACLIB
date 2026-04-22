#ifndef CONSTRAINTS_BATCH_HPP
#define CONSTRAINTS_BATCH_HPP

#include <ilcplex/ilocplex.h>
#include <iostream>
#include <vector>
#include "variables.hpp"

IloConstraintArray createBatchAssignmentConstraints(IloEnv env, BoolVarMatrix a, BoolVarMatrix u, const nodeDataMap &node_map, int numCores, std::vector<ImageBatch> batches);
IloConstraintArray createCoalescedBlockConstraintsBatch(IloEnv env, BoolVarMatrix a, BoolVarMatrix u, BoolVarMatrix c, const nodeDataMap &node_map, PlatformParameters& params, int numCores, std::vector<ImageBatch>& batches);
IloConstraintArray create3DBatchAssignmentConstraints(IloEnv env, BoolMatrix a_previous, BoolVarMatrix a, BoolVar3DMatrix u_batch, const nodeDataMap &node_map, PlatformParameters& params, int numCores, std::vector<ImageBatch>& batches, int granularity, int pixels);
IloConstraintArray create3DCoalescedBlockConstraintsBatch(IloEnv env, BoolVarMatrix a, BoolVar3DMatrix u_3D, BoolVar3DMatrix c_3D, const nodeDataMap &node_map, PlatformParameters& params, int numCores, std::vector<ImageBatch>& batches);
IloConstraintArray createCopyBetweenSPRAMConstraintsBatch(IloEnv env, BoolMatrix a_previous, BoolVarMatrix a, BoolVar3DMatrix u_3D, const nodeDataMap &node_map, int numCores, std::vector<ImageBatch> batches);

#endif // CONSTRAINTS_HPP
