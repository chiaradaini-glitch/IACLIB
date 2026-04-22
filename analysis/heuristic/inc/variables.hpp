#ifndef VARIABLES_HPP
#define VARIABLES_HPP

#include "../inc/common_variables.hpp"
#include <vector>

void initializeBoolMatrix(BoolMatrix& matrix, int rows, int cols);
void initializeBool3DMatrix(Bool3DMatrix& matrix, int dim1, int dim2, int dim3);
void assignUandC(VariablesHiddenLayers &variables, const PlatformParameters &params);
void assign3DUandC(VariablesHiddenLayers &variables, const PlatformParameters &params, VariablesHiddenLayers &variablesPrevious);
int calculateExecutionTime(const VariablesHiddenLayers& variables, const PlatformParameters& params, int core);
int calculateExecutionTime3D(const VariablesHiddenLayers& variables, const PlatformParameters& params, int core);
int findExecutionTime(const std::vector<VariablesHiddenLayers>& variablesLayersVec, const PlatformParameters& params, int numCores);
std::vector<VariablesHiddenLayers> initializeLayerVariables(CNN *cnn, DATA3D* image, PlatformParameters& params, int numCores);

void print2DVariable(const BoolMatrix& variable, const std::string& name);
void print3DVariable(const Bool3DMatrix& variable, const std::string& name);


#endif