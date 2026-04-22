#include "../inc/variables.hpp"

void initializeBoolMatrix(BoolMatrix& matrix, int rows, int cols) {
    matrix.resize(rows, std::vector<bool>(cols, 0));
}

void initializeBool3DMatrix(Bool3DMatrix& matrix, int dim1, int dim2, int dim3) {
    matrix.resize(dim1, std::vector<std::vector<bool>>(dim2, std::vector<bool>(dim3, 0)));
}

void assignUandC(VariablesHiddenLayers &variables, const PlatformParameters &params) {

    int numCores = params.core_count;
    nodeDataMap node_map = variables.node_map;
    int coalescedBlocks = variables.c[0].size();
    int coalescedBlockSize = params.coalesed_block;
    int pixels = variables.u[0].size();

    for (int i = 0; i < pixels; ++i) {
        for (int p = 0; p < numCores; ++p) {
            for (auto& node : node_map) {
                int nodeIdx = node.first;
                if (node.second.pixels.find(i) != node.second.pixels.end()) {
                    if (variables.a[p][nodeIdx] == 1){
                        variables.u[p][i] = 1;
                    }
                }
            }
        }
    }

    for (int p = 0; p < numCores; ++p) {
        for (int blockIndex = 0; blockIndex < coalescedBlocks; ++blockIndex) {
            // Compute start and end indices for the current block
            int startIdx = blockIndex * coalescedBlockSize;
            int endIdx = std::min(startIdx + coalescedBlockSize, pixels);

            // Determine if any pixel in the block is assigned to the core
            bool isBlockAssigned = false;
            for (int j = startIdx; j < endIdx; ++j) {
                if (variables.u[p][j]) {
                    isBlockAssigned = true;
                    break;
                }
            }

            // Set the communication variable for the block
            variables.c[p][blockIndex] = isBlockAssigned;
        }
    }
}

void assign3DUandC(VariablesHiddenLayers &variables, const PlatformParameters &params, VariablesHiddenLayers &variablesPrevious) {
    int numCores = params.core_count;
    nodeDataMap node_map = variables.node_map;
    int coalescedBlocks = variables.c_3D[0][0].size();
    int coalescedBlockSize = params.coalesed_block;
    int pixels = variables.u_3D[0][0].size();

    for (int q = 0; q < numCores; ++q) {
        for (int p = 0; p < numCores; ++p) {
            if (p != q) {
                for (int i = 0; i < pixels; ++i) {
                    bool pixelAssigned = false;
                    for (const auto& node : node_map) {
                        int nodeIdx = node.first;
                        if (node.second.pixels.find(i) != node.second.pixels.end()) {
                            pixelAssigned |= variables.a[q][nodeIdx];
                        }
                    }
                    if (pixelAssigned) {
                        variables.u_3D[q][p][i] = (pixelAssigned && variablesPrevious.a[p][i]);
                    } else {
                        variables.u_3D[q][p][i] = false;
                    }
                }
            }
        }
    }

    for (int q = 0; q < numCores; ++q) {
        for (int p = 0; p < numCores; ++p) {
            for (int blockIndex = 0; blockIndex < coalescedBlocks; ++blockIndex) {
                int startIdx = blockIndex * coalescedBlockSize;
                int endIdx = std::min(startIdx + coalescedBlockSize, pixels);

                bool isBlockAssigned = false;
                for (int j = startIdx; j < endIdx; ++j) {
                    if (variables.u_3D[q][p][j]) {
                        isBlockAssigned = true;
                        break;
                    }
                }
                variables.c_3D[q][p][blockIndex] = isBlockAssigned;
            }
        }
    }
}

int calculateExecutionTime(const VariablesHiddenLayers& variables, const PlatformParameters& params, int core) {
    int executionTime = 0.0;
    int memoryCost = 0.0;
    nodeDataMap node_map = variables.node_map;

    for (auto& node : node_map) {
        int nodeIdx = node.first;
        if (variables.a[core][nodeIdx]) {
            executionTime += node.second.computationTime;
        }
    }

    for (int blockIdx = 0; blockIdx < variables.c[core].size(); ++blockIdx) {
        if (variables.c[core][blockIdx]) {
            memoryCost += params.cost_mem_op;
        }
    }

    executionTime += memoryCost;
    return executionTime;
}

int calculateExecutionTime3D(const VariablesHiddenLayers& variables, const PlatformParameters& params, int core) {
    int executionTime = 0.0;
    int memoryCost = 0.0;
    nodeDataMap node_map = variables.node_map;

    for (auto& node : node_map) {
        int nodeIdx = node.first;
        for (int p = 0; p < params.core_count; ++p) {
            if (variables.a[core][nodeIdx]) {
                executionTime += node.second.computationTime;
            }
        }
    }

    for (int p = 0; p < params.core_count; ++p) {
        for (int blockIdx = 0; blockIdx < variables.c_3D[core][p].size(); ++blockIdx) {
            if (variables.c_3D[core][p][blockIdx]) {
                memoryCost += params.cost_mem_op;
            }
        }
    }

    executionTime += memoryCost;
    return executionTime;
}

int findExecutionTime(const std::vector<VariablesHiddenLayers>& variablesLayersVec, const PlatformParameters& params, int numCores) {
    int totalExecutionTime = 0;

    for (int i = 0; i < variablesLayersVec.size(); i++) {
        const VariablesHiddenLayers& variables = variablesLayersVec[i];
        std::vector<int> coreExecutionTimes(numCores, 0.0); // Array to store execution times for all cores
        for (int j = 0; j < numCores; j++) {
            int executionTime = 0;
            int memoryCost = 0;
            nodeDataMap node_map = variables.node_map;

            for (auto& node : node_map) {
                int nodeIdx = node.first;
                for (int p = 0; p < params.core_count; ++p) {
                    if (variables.a[j][nodeIdx]) {
                        executionTime += node.second.computationTime;
                    }
                }
            }
            coreExecutionTimes[j] += executionTime;

            if (variables.is3D) {
                for (int p = 0; p < numCores; ++p) {
                    for (int blockIdx = 0; blockIdx < variables.c_3D[j][p].size(); ++blockIdx) {
                        if (variables.c_3D[j][p][blockIdx]) {
                            memoryCost += params.cost_mem_op;
                        }
                    }
                }

            } else {
                for (int blockIdx = 0; blockIdx < variables.c[j].size(); ++blockIdx) {
                    if (variables.c[j][blockIdx]) {
                        memoryCost += params.cost_mem_op;
                    }
                }
            }
            coreExecutionTimes[j] += memoryCost;

            // std::cout << "Processing layer: " << variablesLayersVec[i].layer->name << std::endl;
            // std::cout << "  Core " << j << " computation time: " << executionTime << " ms" << std::endl;
            // std::cout << "  Core " << j << " memory cost: " << memoryCost << " ms" << std::endl;
            // std::cout << "  Core " << j << " total execution time: " << coreExecutionTimes[j] << " ms" << std::endl;
        }

        // Find the maximum execution time for this layer
        int maxTimeForLayer = *std::max_element(coreExecutionTimes.begin(), coreExecutionTimes.end());
        totalExecutionTime += maxTimeForLayer;
    }

    // std::cout << totalExecutionTime << std::endl;
    return totalExecutionTime;
}

std::vector<VariablesHiddenLayers> initializeLayerVariables(CNN *cnn, DATA3D* image, PlatformParameters& params, int numCores) {
    std::vector<VariablesHiddenLayers> variablesLayersVec;
    Layer *iterator = cnn->layers;
    DATA3D *input = image;
    DATA3D output;

    while (iterator != NULL) {
        // std::cout << "Processing layer: " << iterator->name << " output shape: "
        //           << iterator->data.shape.width << "x"
        //           << iterator->data.shape.height << "x"
        //           << iterator->data.shape.depth << std::endl;
        // Create nodes and calculate dimensions
        std::vector<Node> nodes_list = createNodesRows(input, iterator, params);
        // for (int i = 0; i < nodes_list.size(); ++i) {
        //     std::cout << "Node ID: " << nodes_list[i].getID() << std::endl;
        //     std::cout << "Computation Time: " << nodes_list[i].getComputationTime() << std::endl;
        //     std::cout << "Memory Size: " << nodes_list[i].getMemorySize() << std::endl;
        //     std::cout << "Memory Cost: " << nodes_list[i].getMemoryCost() << std::endl;
        //     std::cout << "Pixels: ";
        //     for (int pixel : nodes_list[i].pixels) {
        //         std::cout << pixel << " ";
        //     }
        //     std::cout << std::endl;
        //     std::cout << "Operation Indices: ";
        //     for (int opIdx : nodes_list[i].operation_indices) {
        //         std::cout << opIdx << " ";
        //     }
        //     std::cout << std::endl;
        //     std::cout << "----------------------------------------" << std::endl;
        // }
        int numNodes = nodes_list.size();
        int pixels = input->shape.depth * input->shape.height * input->shape.width;
        int coalesced_blocks = (pixels + params.coalesed_block - 1) / params.coalesed_block;
        nodeDataMap node_map = node_translation(nodes_list, pixels);

        // Initialize layer variables
        VariablesHiddenLayers layerVariables;
        layerVariables.node_map = node_map;
        layerVariables.layer = iterator;
        variablesLayersVec.push_back(layerVariables);
        // Prepare for next iteration
        initialize_DATA3D(
            &output,
            iterator->data.shape.width,
            iterator->data.shape.height,
            iterator->data.shape.depth
        );

        input = &output;
        iterator = iterator->top;
    }

    return variablesLayersVec;
}

void print2DVariable(const BoolMatrix& variable, const std::string& name) {
    std::cout << "Printing " << name << " (2D Variable):" << std::endl;
    for (size_t i = 0; i < variable.size(); ++i) {
        std::cout << "Core " << i << ": ";
        for (size_t j = 0; j < variable[i].size(); ++j) {
            std::cout << variable[i][j] << " ";
        }
        std::cout << std::endl;
    }
    std::cout << std::endl;
}

void print3DVariable(const Bool3DMatrix& variable, const std::string& name) {
    std::cout << "Printing " << name << " (3D Variable):" << std::endl;
    for (size_t core = 0; core < variable.size(); ++core) {
        std::cout << "Core " << core << ":" << std::endl;
        for (size_t producerCore = 0; producerCore < variable[core].size(); ++producerCore) {
            std::cout << "  Producer Core " << producerCore << ": ";
            for (size_t blockIdx = 0; blockIdx < variable[core][producerCore].size(); ++blockIdx) {
                std::cout << variable[core][producerCore][blockIdx] << " ";
            }
            std::cout << std::endl;
        }
    }
    std::cout << std::endl;
}
