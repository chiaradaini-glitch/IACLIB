#ifndef PRINT_HPP
#define PRINT_HPP

#include <iostream>
#include <ilcplex/ilocplex.h>
#include "variables.hpp"
#include <map>
#include <vector>
#include <algorithm>
#include "../inc/node.hpp"

void printA(BoolVarMatrix a, int numCores);
void printU(BoolVarMatrix c, int numCores);
void printValuesA(BoolVarMatrix a, IloCplex &cplex, int numCores);
void printSolutionConv(IloCplex &cplex, BoolVarMatrix a, BoolVarMatrix c, int numCores, PlatformParameters& params, nodeDataMap node_map, int intermediate_deadline);
void printSolutionPool(IloCplex &cplex, BoolVarMatrix a, BoolVarMatrix c, int numCores, PlatformParameters& params, nodeDataMap node_map, int convExecution, int deadline);
void printValuesU(BoolVarMatrix u, IloCplex &cplex, int numCores);
void printValuesC(BoolVarMatrix c, IloCplex &cplex, int numCores);
void boolVarMatrixToMatrixAndPrint(const BoolVarMatrix& u, int numCores, int pixels, int matrixRows, int matrixCols, IloCplex& cplex);
void printSolution(IloCplex &cplex, BoolVarMatrix a, PlatformParameters& params);
void printValuesC3D(BoolVar3DMatrix c, IloCplex &cplex, int numCores);
void printValuesU3D(BoolVar3DMatrix u, IloCplex &cplex, int numCores);
void printStatus(IloCplex &cplex, BoolVarMatrix& a_conv, BoolVarMatrix& a_pool, BoolVarMatrix c, BoolVar3DMatrix c_3D, PlatformParameters& params, nodeDataMap conv_node_map, nodeDataMap pool_node_map, int global_deadline);
void boolVar3DMatrixToMatrixAndPrint(const BoolVar3DMatrix& u, int numCores, int pixels, int matrixRows, int matrixCols, IloCplex& cplex);
void printAndReconstructConvolutionOutput(BoolVarMatrix& a_conv, IloCplex& cplex, int numCores, int pixels, int matrixRows, int matrixCols);
int getMaxExecutionTime(IloCplex &cplex, BoolVarMatrix a, BoolVarMatrix c, int numCores, PlatformParameters& params, nodeDataMap node_map);
int getMaxExecutionTimeGlobal(IloEnv env, const std::vector<GlobalVariablesLayers>& globalVariablesLayersVec, PlatformParameters& params, int numCores, int deadline, IloCplex& cplex);
int countOnesInC(BoolVarMatrix c, IloCplex &cplex, int numCores);
int countOnesInC3D(BoolVar3DMatrix c, IloCplex &cplex, int numCores);
int getMaxExecutionTime3D(IloCplex &cplex, BoolVarMatrix a, BoolVar3DMatrix c_3D, int numCores, PlatformParameters& params, nodeDataMap node_map);
void reconstructAndPrintUMatrix(BoolVarMatrix u_batch, IloCplex &cplex, int numCores, 
                                const std::vector<ImageBatch>& batches, 
                                int imageHeight, int imageWidth, int imageDepth);
                                
#endif // PRINT_HPP
