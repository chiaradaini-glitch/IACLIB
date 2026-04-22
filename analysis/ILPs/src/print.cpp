#include "../inc/print.hpp"
#include "../inc/variables.hpp"
#include <cmath>
#include <map>
#include <vector>
#include <algorithm>
#include "../inc/node.hpp"

void printA(BoolVarMatrix a, int numCores) {
    std::cout << "Assignment of tasks to cores a[core][task]:" << std::endl;
    for (int j = 0; j < numCores; ++j) {
        for (int i = 0; i < a[0].getSize(); ++i) {
            std::cout << "a[" << j << "][" << i << "] = " << a[j][i] << " (Task " << i << " assigned to Core " << j << ")" << std::endl;
        }
    }
    std::cout << std::endl;
}

void printU(BoolVarMatrix u, int numCores) {
    std::cout << "Pixels assignement:" << std::endl;
    for (int j = 0; j < numCores; ++j) {
        std::cout << "Core " << j << ": [ ";
        for (int i = 0; i < u[0].getSize(); ++i) {
            std::cout << u[j][i] << " ";
        }
        std::cout << "]" << std::endl;
    }
    std::cout << std::endl;
}

void printSolutionConv(IloCplex &cplex, BoolVarMatrix a, BoolVarMatrix c, int numCores, PlatformParameters& params, nodeDataMap node_map, int intermediate_deadline) {
    // Output the solution status and objective value
    // std::cout << "Solution status: " << cplex.getStatus() << std::endl;
    // std::cout << "Objective value: " << cplex.getObjValue() << std::endl;
    std::cout << std::endl;

    // // Output the assignment of tasks to cores
    // for (int j = 0; j < numCores; ++j) {
    //     for (int i = 0; i < a[0].getSize(); ++i) {
    //         if (cplex.getValue(a[j][i]) > 0.5) {
    //             std::cout << "Task " << i << " is assigned to core " << j << std::endl;
    //         }
    //     }
    // }
    // std::cout << std::endl;

    // std::cout << "Node Allocation for Convolution Layer:" << std::endl;
    // for (int p = 0; p < a.getSize(); ++p) {
    //     std::cout << "Nodes on Core " << p << ": ";
    //     for (int i = 0; i < a[0].getSize(); ++i) {
    //         if (cplex.getValue(a[p][i])) {
    //             std::cout << i << " ";
    //         }
    //     }
    //     std::cout << std::endl;
    // }
    // std::cout << std::endl;

    // Output memory constraints
    std::cout << "Memory Constraints:" << std::endl;
    for (int p = 0; p < numCores; ++p) {
        IloNum memoryUsed = 0;
        for (int i = 0; i < c[0].getSize(); i++) {
            memoryUsed += cplex.getValue(c[p][i]) * params.coalesed_block;
        }
        for (int i = 0; i < a[0].getSize(); i++) {
            memoryUsed += cplex.getValue(a[p][i]);
        }
        std::cout << "Memory used in core " << p << ": " << memoryUsed << " bytes on " << params.mem_per_core << " bytes." << std::endl;
    }
    std::cout << std::endl;

    // std::cout << "Maximum execution time: " << cplex.getObjValue() << std::endl;

    // int count = 0;
    // for (int i = 0; i < c.getSize(); ++i) {
    //     for (int j = 0; j < c[i].getSize(); ++j) {
    //         if (cplex.getValue(c[i][j]) == 1) {
    //             count++;
    //         }
    //     }
    // }

    // std::cout << "Communication required for convolution: " << count+ << std::endl;

    std::cout << std::endl;
    
    // Output time constraints
    std::cout << "Time Constraints:" << std::endl;
    for (int p = 0; p < numCores; ++p) {
        IloNum timeUsed = 0;
        for (auto& node : node_map) {
            int nodeIdx = node.first;
            timeUsed += cplex.getValue(a[p][nodeIdx]) * node.second.computationTime;
        }
        for ( int i = 0; i < c[0].getSize(); i++) {
            timeUsed += cplex.getValue(c[p][i]) * params.cost_mem_op;
            // coreDeadline += ((c[p][i] * size_of_element * C) / params.copy_size) * params.copy_cost;
        }
        std::cout << "Execution time on core " << p << ": " << timeUsed << " < " << intermediate_deadline << std::endl;
    }
    std::cout << std::endl;
}

int getMaxExecutionTime(IloCplex &cplex, BoolVarMatrix a, BoolVarMatrix c, int numCores, PlatformParameters& params, nodeDataMap node_map) {
    int maxTimeUsed = 0;  // Initialize the maximum time to 0 or a sufficiently small value

    for (int p = 0; p < numCores; ++p) {
        int timeUsed = 0;
        // Calculate the execution time for the current core p

        for (auto& node : node_map) {
            int nodeIdx = node.first;
            timeUsed += cplex.getValue(a[p][nodeIdx]) * node.second.computationTime;
        }

        for (int i = 0; i < c[0].getSize(); i++) {
            timeUsed += cplex.getValue(c[p][i]) * params.cost_mem_op;
        }

        // Update maxTimeUsed if the current core's execution time is greater
        if (timeUsed > maxTimeUsed) {
            maxTimeUsed = timeUsed;
        }
    }

    return maxTimeUsed;  // Return the maximum execution time found
}

int getMaxExecutionTime3D(IloCplex &cplex, BoolVarMatrix a, BoolVar3DMatrix c_3D, int numCores, PlatformParameters& params, nodeDataMap node_map) {
    int maxTimeUsed = 0;  // Initialize the maximum time to 0 or a sufficiently small value

    for (int p = 0; p < numCores; ++p) {
        int timeUsed = 0;

        // Calculate the execution time for the current core p
        for (auto& node : node_map) {
            int nodeIdx = node.first;
            timeUsed += cplex.getValue(a[p][nodeIdx]) * node.second.computationTime;
        }

        for (int i = 0; i < c_3D[0][0].getSize(); i++) {
            for (int q = 0; q < numCores; ++q) {
                if ( q != p) {
                    timeUsed += cplex.getValue(c_3D[p][q][i]) * params.cost_mem_op;
                }
            }
        }

        // Update maxTimeUsed if the current core's execution time is greater
        if (timeUsed > maxTimeUsed) {
            maxTimeUsed = timeUsed;
        }
    }

    return maxTimeUsed;  // Return the maximum execution time found
}

int getMaxExecutionTimeGlobal(IloEnv env, const std::vector<GlobalVariablesLayers>& globalVariablesLayersVec, PlatformParameters& params, int numCores, int deadline, IloCplex& cplex) {
    int totalTimeUsed = 0;

    for (const auto& layerVars : globalVariablesLayersVec) {
        int maxTimeUsed = 0;  // Reset maxTimeUsed for each layer

        for (int p = 0; p < numCores; ++p) {
            int timeUsed = 0;

            // Calculate the execution time for the current core p
            for (const auto& node : layerVars.node_map) {
                int nodeIdx = node.first;
                timeUsed += cplex.getValue(layerVars.a[p][nodeIdx]) * node.second.computationTime;
            }

            if (!layerVars.is3D) {
                for (int i = 0; i < layerVars.c[0].getSize(); i++) {
                    timeUsed += cplex.getValue(layerVars.c[p][i]) * params.cost_mem_op;
                }
            } else {
                for (int i = 0; i < layerVars.c_3D[0][0].getSize(); i++) {
                    for (int q = 0; q < numCores; ++q) {
                        timeUsed += cplex.getValue(layerVars.c_3D[p][q][i]) * params.cost_mem_op;
                    }
                }
            }

            // Update maxTimeUsed if the current core's execution time is greater
            if (timeUsed > maxTimeUsed) {
                maxTimeUsed = timeUsed;
            }
        }

        totalTimeUsed += maxTimeUsed;  // Add the max time used for this layer to the total
    }

    return totalTimeUsed;  // Return the total execution time
}

void printSolutionPool(IloCplex &cplex, BoolVarMatrix a, BoolVarMatrix c, int numCores, PlatformParameters& params, nodeDataMap node_map, int convExecution, int deadline) {
    // Output the solution status and objective value
    std::cout << "Solution status: " << cplex.getStatus() << std::endl;
    std::cout << "Objective value: " << cplex.getObjValue() << std::endl;
    std::cout << std::endl;

    // std::cout << "Node Allocation for Pooling Layer:" << std::endl;
    // for (int p = 0; p < a.getSize(); ++p) {
    //     std::cout << "Nodes on Core " << p << ": ";
    //     for (int i = 0; i < a[0].getSize(); ++i) {
    //         if (cplex.getValue(a[p][i])) {
    //             std::cout << i << " ";
    //         }
    //     }
    //     std::cout << std::endl;
    // }
    // std::cout << std::endl;

    // Output memory constraints
    std::cout << "Memory Constraints:" << std::endl;
    for (int p = 0; p < numCores; ++p) {
        IloNum memoryUsed = 0;
        for (int i = 0; i < c[0].getSize(); i++) {
            memoryUsed += cplex.getValue(c[p][i]) * sizeof(float) * params.coalesed_block;
        }
        std::cout << "Memory used in core " << p << ": " << memoryUsed << " bytes on " << params.mem_per_core << " bytes." << std::endl;
    }
    std::cout << std::endl;
    
    // Output time constraints
    std::cout << "Time Constraints:" << std::endl;
    for (int p = 0; p < numCores; ++p) {
        IloNum timeUsed = 0;
        for (auto& node : node_map) {
            int nodeIdx = node.first;
            timeUsed += cplex.getValue(a[p][nodeIdx]) * node.second.computationTime;
        }
        for ( int i = 0; i < c[0].getSize(); i++) {
            timeUsed += cplex.getValue(c[p][i]) * params.cost_mem_op;
            // coreDeadline += ((c[p][i] * size_of_element * C) / params.copy_size) * params.copy_cost;
        }
        std::cout << "Execution time on core " << p << ": " << timeUsed + convExecution << " < " << deadline << std::endl;
    }
    std::cout << std::endl;
}

void printSolution(IloCplex &cplex, BoolVarMatrix a, PlatformParameters& params) {
    for (int p = 0; p < a.getSize(); ++p) {
        std::cout << "Nodes on Core " << p << ": ";
        for (int i = 0; i < a[0].getSize(); ++i) {
            if (cplex.getValue(a[p][i]) > 0.5) {
                std::cout << i << " ";
            }
        }
        std::cout << std::endl;
    }
    std::cout << std::endl;

}

void printAndReconstructConvolutionOutput(BoolVarMatrix& a, IloCplex& cplex, int numCores, int pixels, int matrixRows, int matrixCols) {
    std::vector<std::vector<std::vector<int>>> convOutput(numCores, std::vector<std::vector<int>>(matrixRows, std::vector<int>(matrixCols, 0)));
    // Reconstruct the convolution output matrix
    std::cout << "Reconstructed Convolution Output Matrix:" << std::endl;
    for (int core = 0; core < numCores; ++core) {
        std::cout << "Core " << core << " Matrix:" << std::endl;
        int i = 0;
        for (int row = 0; row < matrixRows; ++row) {
            for (int col = 0; col < matrixCols; ++col) {
                convOutput[core][row][col] = cplex.getValue(a[core][i]) > 0.5 ? 1 : 0;
                i++;
                std::cout << convOutput[core][row][col] << " ";
            }
            std::cout << std::endl;
        }
        std::cout << std::endl;
    }
}

void printStatus(IloCplex &cplex, BoolVarMatrix& a_conv, BoolVarMatrix& a_pool, BoolVarMatrix c, BoolVar3DMatrix c_3D, PlatformParameters& params, nodeDataMap conv_node_map, nodeDataMap pool_node_map, int global_deadline) {
    // Output the solution status and objective value
    std::cout << "Solution status: " << cplex.getStatus() << std::endl;
    // std::cout << "Objective value: " << cplex.getObjValue() << std::endl;
    std::cout << std::endl;

    // Output memory constraints
    std::cout << "Memory Constraints:" << std::endl;
    for (int q = 0; q < params.core_count; ++q) {
        IloNum memoryUsed = 0;

        for (int p = 0; p < params.core_count; ++p) {
            for (int i = 0; i < c[p].getSize(); i++) {
                memoryUsed += cplex.getValue(c[p][i]) * sizeof(float) * params.coalesed_block;
            }
            for (int i = 0; i < c_3D[q][p].getSize(); i++) {
                memoryUsed += cplex.getValue(c_3D[q][p][i]) * sizeof(float) * params.coalesed_block;
            }
        }
        std::cout << "Memory used in core " << q << ": " << memoryUsed << " bytes on " << params.mem_per_core << " bytes." << std::endl;
    }
    std::cout << std::endl;

    // Output time constraints
    std::cout << "Time Constraints:" << std::endl;
    for (int p = 0; p < params.core_count; ++p) {
        IloNum timeUsed = 0;
        for (auto& node : conv_node_map) {
            int nodeIdx = node.first;
            timeUsed += cplex.getValue(a_conv[p][nodeIdx]) * node.second.computationTime;
        }
        for (auto& node : pool_node_map) {
            int nodeIdx = node.first;
            timeUsed += cplex.getValue(a_pool[p][nodeIdx]) * node.second.computationTime;
        }
        for (int i = 0; i < c[p].getSize(); i++) {
            timeUsed += cplex.getValue(c[p][i]) * params.cost_mem_op;
            // coreDeadline += ((c[p][i] * size_of_element * C) / params.copy_size) * params.copy_cost;
        }
        for (int q = 0; q < params.core_count; ++q) {
            for (int i = 0; i < c_3D[p][q].getSize(); i++) {
                if (p != q) {
                    timeUsed += cplex.getValue(c_3D[p][q][i]) * params.cost_mem_op;
                }
            }
        }

        std::cout << "Execution time on core " << p << ": " << timeUsed << " < " << global_deadline << std::endl;
    }
    std::cout << std::endl;
}


void printValuesA(BoolVarMatrix a, IloCplex &cplex, int numCores) {
    std::cout << "Task Assignments to Cores (Visual Representation):" << std::endl;
    for (int i = 0; i < numCores; ++i) {
        std::cout << "Core " << i << " assignment (1 = Assigned, 0 = Not Assigned):" << std::endl;
        
        int assignedTasks = 0;  // Count assigned tasks
        for (int j = 0; j < a[0].getSize(); ++j) {
            double value = cplex.getValue(a[i][j]);
            if (std::fabs(value) < 1e-9) {  // If close to zero, set it to zero
                value = 0.0;
            }
            if (value > 0.5) {
                std::cout << "1 ";  // Task assigned
                assignedTasks++;    // Increase count
            } else {
                std::cout << "0 ";  // Task not assigned
            }
        }
        
        std::cout << std::endl;  // Newline for better formatting
        std::cout << "Total assigned tasks for Core " << i << ": " << assignedTasks << std::endl;
    }
    std::cout << std::endl; // Add an empty line at the end for separation
}

void printValuesU(BoolVarMatrix u, IloCplex &cplex, int numCores) {
    std::cout << "Values of pixels u:" << std::endl;
    for (int p = 0; p < numCores; ++p) {
        std::cout << "Core " << p << ": [ ";
        for (int i = 0; i < u[0].getSize(); ++i) {
            double value = cplex.getValue(u[p][i]);
            // Check if the value is close to zero
            if (std::fabs(value) < 1e-9) {
                value = 0.0; // Set the value to 0 if it's close to zero
            }
            std::cout << value << " ";
        }
        std::cout << "]" << std::endl;
    }
    std::cout << std::endl; // Add an empty line at the end
}

void printValuesC(BoolVarMatrix c, IloCplex &cplex, int numCores) {
    std::cout << "Values of coalesced block c:" << std::endl;
    for (int p = 0; p < numCores; ++p) {
        std::cout << "Core " << p << ": [ ";
        for (int i = 0; i < c[0].getSize(); ++i) {
            double value = cplex.getValue(c[p][i]);
            // Check if the value is close to zero
            if (std::fabs(value) < 1e-9) {
                value = 0.0; // Set the value to 0 if it's close to zero
            }
            std::cout << value << " ";
        }
        std::cout << "]" << std::endl;
    }
    std::cout << std::endl; // Add an empty line at the end
}

int countOnesInC(BoolVarMatrix c, IloCplex &cplex, int numCores) {
    int count = 0;
    
    for (int p = 0; p < numCores; ++p) {
        for (int i = 0; i < c[0].getSize(); ++i) {
            double value = cplex.getValue(c[p][i]);
            // Check if the value is close to one
            if (std::fabs(value - 1.0) < 1e-9) {
                count++;  // Increment the counter if the value is close to 1
            }
        }
    }
    
    return count;
}

void boolVarMatrixToMatrixAndPrint(const BoolVarMatrix& u, int numCores, int pixels, int matrixRows, int matrixCols, IloCplex& cplex) {
    std::vector<std::vector<std::vector<int>>> result(numCores, std::vector<std::vector<int>>(matrixRows, std::vector<int>(matrixCols, 0)));
    for (int core = 0; core < numCores; ++core) {
        std::cout << "Pixels loaded on Core " << core << ":\n";
        int i = 0;
        for (int row = 0; row < matrixRows; ++row) {
            for (int col = 0; col < matrixCols; ++col) {
                result[core][row][col] = cplex.getValue(u[core][i]) > 0.5 ? 1 : 0;
                i++;
                std::cout << result[core][row][col] << " ";
            }
            std::cout << "\n";
        }
        std::cout << "\n";
    }
}

void boolVar3DMatrixToMatrixAndPrint(const BoolVar3DMatrix& u, int numCores, int pixels, int matrixRows, int matrixCols, IloCplex& cplex) {
    std::vector<std::vector<std::vector<int>>> result(numCores, std::vector<std::vector<int>>(matrixRows, std::vector<int>(matrixCols, 0)));
    for (int p = 0; p < numCores; ++p) {
        for (int q = 0; q < numCores; ++q) {
            std::cout << "Core " << p << " <-- Core " << q << ":";
            std::cout << std::endl;
            int i = 0;
            for (int row = 0; row < matrixRows; ++row) {
                for (int col = 0; col < matrixCols; ++col) {
                    if (i < pixels) {
                        double value = cplex.getValue(u[p][q][i]);
                        result[p][row][col] = value > 0.5 ? 1 : 0;
                        i++;
                    } else {
                        result[p][row][col] = 0;
                    }
                    std::cout << result[p][row][col] << " ";
                }
                std::cout << "\n";
            }
            std::cout << std::endl;
        }
    }
    std::cout << std::endl; // Add an empty line at the end
}


void printValuesU3D(BoolVar3DMatrix u, IloCplex &cplex, int numCores) {
    std::cout << "Values of pixels u:" << std::endl;
    for (int p = 0; p < numCores; ++p) {
        for (int q = 0; q < numCores; ++q) {
            std::cout << "Core " << p << " <-- Core " << q << ": [ ";
            for (int i = 0; i < u[0][0].getSize(); ++i) {
                double value = cplex.getValue(u[p][q][i]);
                // Check if the value is close to zero
                if (std::fabs(value) < 1e-9) {
                    value = 0.0; // Set the value to 0 if it's close to zero
                }
                std::cout << value << " ";
            }
            std::cout << "]" << std::endl;
        }
        std::cout << std::endl;
    }
    std::cout << std::endl; // Add an empty line at the end
}

void printValuesC3D(BoolVar3DMatrix c, IloCplex &cplex, int numCores) {
    std::cout << "Values of coalesced block c:" << std::endl;
    for (int p = 0; p < numCores; ++p) {
        for (int q = 0; q < numCores; ++q) {
            std::cout << "Core " << p << " <-- Core " << q << ": [ ";
            for (int i = 0; i < c[0][0].getSize(); ++i) {

                double value = cplex.getValue(c[p][q][i]);
                // Check if the value is close to zero
                if (std::fabs(value) < 1e-9) {
                    value = 0.0; // Set the value to 0 if it's close to zero
                }
                std::cout << value << " ";
            }
            std::cout << "]" << std::endl;
        }
        std::cout << std::endl;
    }
    std::cout << std::endl; // Add an empty line at the end
}

int countOnesInC3D(BoolVar3DMatrix c, IloCplex &cplex, int numCores) {
    int count = 0;

    for (int p = 0; p < numCores; ++p) {
        for (int q = 0; q < numCores; ++q) {
            for (int i = 0; i < c[0][0].getSize(); ++i) {
                double value = cplex.getValue(c[p][q][i]);
                // Check if the value is close to one
                if (std::fabs(value - 1.0) < 1e-9) {
                    count++;  // Increment the counter if the value is close to 1
                }
            }
        }
    }

    return count;
}

void reconstructAndPrintUMatrix(BoolVarMatrix u_batch, IloCplex &cplex, int numCores, 
                                const std::vector<ImageBatch>& batches, 
                                int imageHeight, int imageWidth, int imageDepth) {
    std::cout << "Reconstructed 3D Matrix u (Core-wise):" << std::endl;

    for (int core = 0; core < numCores; ++core) {
        std::cout << "Core " << core << ":" << std::endl;

        // Initialize the 3D matrix for this core
        std::vector<std::vector<std::vector<int>>> u_matrix(imageDepth,
            std::vector<std::vector<int>>(imageHeight, std::vector<int>(imageWidth, 0)));

        // Populate the 3D matrix using the batch information
        for (size_t batchIndex = 0; batchIndex < batches.size(); ++batchIndex) {
            const ImageBatch& batch = batches[batchIndex];
            double value = cplex.getValue(u_batch[core][batchIndex]);

            // If the batch is assigned to the core, update corresponding pixels
            if (value > 0.5) {
                for (int pixelIndex : batch.pixels) {
                    int d = pixelIndex / (imageHeight * imageWidth);
                    int remaining = pixelIndex % (imageHeight * imageWidth);
                    int row = remaining / imageWidth;
                    int col = remaining % imageWidth;

                    u_matrix[d][row][col] = 1; // Assign value
                }
            }
        }

        // Print the reconstructed 3D matrix
        for (int d = 0; d < imageDepth; ++d) {
            std::cout << "Depth " << d << ":" << std::endl;
            for (int row = 0; row < imageHeight; ++row) {
                for (int col = 0; col < imageWidth; ++col) {
                    std::cout << u_matrix[d][row][col] << " ";
                }
                std::cout << "\n";
            }
            std::cout << "\n"; // Separate depth slices
        }
        std::cout << "\n"; // Separate cores
    }
}

