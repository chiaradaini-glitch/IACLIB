#include "../inc/constraints.hpp"

IloConstraintArray createNodeAssignmentConstraints(IloEnv env, BoolVarMatrix a, int numCores, int granularity) {
    IloConstraintArray constraints(env);
    for (int i = 0; i < a[0].getSize(); ++i) {
        IloExpr taskAssigned(env);
        for (int p = 0; p < numCores; ++p) {
            taskAssigned += a[p][i];
        }
        std::string constraintName = "TaskAssignedToOneCore_" + std::to_string(i);
        IloConstraint taskAssignmentConstraint(taskAssigned == 1);
        taskAssignmentConstraint.setName(constraintName.c_str());
        constraints.add(taskAssignmentConstraint);
        taskAssigned.end();
    }
    return constraints;
}

IloConstraintArray createPixelAssignmentConstraints(IloEnv env, BoolVarMatrix a, BoolVarMatrix u, const nodeDataMap &node_map, int numCores, int pixels) {
    IloConstraintArray constraints(env);
    for (int i = 0; i < pixels; ++i) {
        for (int p = 0; p < numCores; ++p) {
            IloExpr pixelAssigned(env);
            for (auto& node : node_map) {
                int nodeIdx = node.first;
                if (node.second.pixels.find(i) != node.second.pixels.end()) {
                    pixelAssigned += a[p][nodeIdx];
                }
            }
            // Constraint: u[p][i] == 1 if at least one node assigned to core p covers pixel i
            constraints.add(u[p][i] <= pixelAssigned);
            constraints.add(pixelAssigned <= u[p][i] * a[0].getSize()); // numNodes ensures it's not violated due to multiple assignments
            pixelAssigned.end();
        }
    }
    return constraints;
}

IloConstraintArray create3DPixelAssignmentConstraints(IloEnv env, BoolMatrix a_previous, BoolVarMatrix a, BoolVar3DMatrix u_3D, const nodeDataMap &node_map, int numCores, int pixels, int granularity) {
    IloConstraintArray constraints(env);
    int numGroupedPixels = pixels / granularity;
    for (int q = 0; q < numCores; ++q) {
        for (int i = 0; i < numGroupedPixels; ++i) {
            IloExpr pixelAssigned(env);
            for (int offset = 0; offset < granularity; ++offset) {
                int pixelIdx = i * granularity + offset;
                for (const auto& node : node_map) {
                    int nodeIdx = node.first;
                    if (node.second.pixels.find(pixelIdx) != node.second.pixels.end()) {
                        pixelAssigned += a[q][nodeIdx];
                        break;
                    }
                }
            }
            IloBoolVar pixelAssignedBinary(env);
            constraints.add(pixelAssignedBinary == (pixelAssigned >= 1));
            for (int p = 0; p < numCores; ++p) {
                for (int offset = 0; offset < granularity; ++offset) {
                    int pixelIdx = i * granularity + offset;
                    constraints.add(u_3D[q][p][pixelIdx] <= pixelAssignedBinary);
                    constraints.add(u_3D[q][p][pixelIdx] <= a_previous[p][i]);
                    constraints.add(u_3D[q][p][pixelIdx] >= pixelAssignedBinary + a_previous[p][i] - 1);
                }
            }
            pixelAssigned.end();
        }
    }
    return constraints;
}

IloConstraintArray create3DPixelAssignmentConstraintsGlobal(IloEnv env, BoolVarMatrix a_previous, BoolVarMatrix a, BoolVar3DMatrix u_3D, const nodeDataMap &node_map, int numCores, int pixels, int granularity) {
    IloConstraintArray constraints(env);
    int numGroupedPixels = pixels / granularity;
    for (int q = 0; q < numCores; ++q) {
        for (int i = 0; i < numGroupedPixels; ++i) {
            IloExpr pixelAssigned(env);
            for (int offset = 0; offset < granularity; ++offset) {
                int pixelIdx = i * granularity + offset;
                for (const auto& node : node_map) {
                    int nodeIdx = node.first;
                    if (node.second.pixels.find(pixelIdx) != node.second.pixels.end()) {
                        pixelAssigned += a[q][nodeIdx];
                        break;
                    }
                }
            }
            IloBoolVar pixelAssignedBinary(env);
            constraints.add(pixelAssignedBinary == (pixelAssigned >= 1));
            for (int p = 0; p < numCores; ++p) {
                for (int offset = 0; offset < granularity; ++offset) {
                    int pixelIdx = i * granularity + offset;
                    constraints.add(u_3D[q][p][pixelIdx] <= pixelAssignedBinary);
                    constraints.add(u_3D[q][p][pixelIdx] <= a_previous[p][i]);
                    constraints.add(u_3D[q][p][pixelIdx] >= pixelAssignedBinary + a_previous[p][i] - 1);
                }
            }
            pixelAssigned.end();
        }
    }
    return constraints;
}

IloExpr createCoalescedBlockExpression(IloEnv env, BoolVarMatrix u, int coreIndex, int blockIndex, int coalescedBlockSize, int pixels) {
    IloExpr orExpr(env);
    int startIdx = blockIndex * coalescedBlockSize;
    int endIdx = std::min(startIdx + coalescedBlockSize, pixels);
    for (int j = startIdx; j < endIdx; ++j) {
        orExpr += u[coreIndex][j];
    }
    return orExpr;
}

IloConstraintArray createCoalescedBlockConstraints(IloEnv env, BoolVarMatrix a, BoolVarMatrix u, BoolVarMatrix c, const nodeDataMap &node_map, PlatformParameters& params, int numCores, int pixels) {
    IloConstraintArray constraints(env);
    int C = params.coalesed_block;
    int coalesced_blocks = (pixels + C - 1) / C; // Compute the number of coalesced blocks correctly
    for (int p = 0; p < numCores; ++p) {
        for (int i = 0; i < coalesced_blocks; ++i) {
            IloExpr orExpr = createCoalescedBlockExpression(env, u, p, i, C, pixels);
            std::string constraintName = "Coalesced_BlockConstraintCore_" + std::to_string(p) + "_" + std::to_string(i);
            IloConstraint orConstraint(c[p][i] == (orExpr >= 1));
            constraints.add(orConstraint);
            orConstraint.setName(constraintName.c_str());
            orExpr.end();
        }
    }
    return constraints;
}

IloExpr create3DCoalescedBlockExpressionGlobal(IloEnv env, BoolVar3DMatrix u, int p, int q, int blockIndex, int coalescedBlockSize, int pixels) {
    IloExpr orExpr(env);
    int startIdx = blockIndex * coalescedBlockSize;
    int endIdx = std::min(startIdx + coalescedBlockSize, pixels);
    for (int j = startIdx; j < endIdx; ++j) {
        orExpr += u[p][q][j];
    }
    return orExpr;
}

IloConstraintArray create3DCoalescedBlockConstraints(IloEnv env, BoolVarMatrix a, BoolVar3DMatrix u, BoolVar3DMatrix c, const nodeDataMap &node_map, PlatformParameters& params, int numCores, int pixels) {
    IloConstraintArray constraints(env);
    int C = params.coalesed_block;
    int coalesced_blocks = (pixels + C - 1) / C; // Compute the number of coalesced blocks correctly
    for (int q = 0; q < numCores; ++q) {
        for (int p = 0; p < numCores; ++p) {
            for (int i = 0; i < coalesced_blocks; ++i) {
                IloExpr orExpr = create3DCoalescedBlockExpressionGlobal(env, u, p, q, i, C, pixels);
                std::string constraintName = "3DCoalesced_BlockConstraintCore_" + std::to_string(p) + "_" + std::to_string(q) + "_" + std::to_string(i);
                IloConstraint orConstraint(c[p][q][i] == (orExpr >= 1));
                constraints.add(orConstraint);
                orConstraint.setName(constraintName.c_str());
                orExpr.end();
            }
        }
    }
    return constraints;
}

IloConstraintArray createMemoryConstraints(IloEnv env, BoolVarMatrix a, BoolVarMatrix c, PlatformParameters& params, int numCores) {
    IloConstraintArray constraints(env);
    const int size_of_element = sizeof(float);
    int C = params.coalesed_block;
    for (int p = 0; p < numCores; ++p) {
        IloExpr coreMemory(env);
        for ( int i = 0; i < c[0].getSize(); i++) {
            coreMemory += c[p][i] * C;
        }
        for ( int i = 0; i < a[0].getSize(); i++) {
            coreMemory += a[p][i];
        }
        std::string constraintName = "MemoryConstraintCore_" + std::to_string(p);      
        IloConstraint orConstraint(coreMemory <= params.mem_per_core);
        constraints.add(orConstraint);
        orConstraint.setName(constraintName.c_str());
        coreMemory.end();
    }
    return constraints;

}


IloConstraintArray createMemoryConstraints3D(IloEnv env, BoolVarMatrix a, BoolVar3DMatrix c_3D, PlatformParameters& params, int numCores) {
    IloConstraintArray constraints(env);
    const int size_of_element = sizeof(float);
    int C = params.coalesed_block;

    for (int q = 0; q < numCores; ++q) {
        IloExpr coreMemory(env);
        for (int p = 0; p < numCores; ++p) {
            for (int i = 0; i < c_3D[0][0].getSize(); i++) {
                coreMemory += c_3D[q][p][i] * C;
            }
        }
        std::string constraintName = "MemoryConstraint3DCore_" + std::to_string(q);      
        IloConstraint orConstraint(coreMemory <= params.mem_per_core);
        constraints.add(orConstraint);
        orConstraint.setName(constraintName.c_str());
        coreMemory.end();
    }
    return constraints;
}

IloConstraintArray createMemoryConstraintsGlobal(IloEnv env, const std::vector<GlobalVariablesLayers>& globalVariablesLayersVec, PlatformParameters& params, int numCores) {
    IloConstraintArray constraints(env);
    const int size_of_element = sizeof(float);
    int C = params.coalesed_block;

    for (int q = 0; q < numCores; ++q) {
        IloExpr coreMemory(env);
        for (size_t layerIndex = 0; layerIndex < globalVariablesLayersVec.size(); ++layerIndex) {
            const GlobalVariablesLayers& layerVars = globalVariablesLayersVec[layerIndex];
            if (!layerVars.is3D) {
                const BoolVarMatrix& c = layerVars.c;
                for (int i = 0; i < globalVariablesLayersVec[layerIndex].c[0].getSize(); i++) {
                    coreMemory += globalVariablesLayersVec[layerIndex].c[q][i] * size_of_element * C;
                }
            } else {
                const BoolVar3DMatrix& c_3D = layerVars.c_3D;
                for (int p = 0; p < numCores; ++p) {
                    for (int i = 0; i < globalVariablesLayersVec[layerIndex].c_3D[0][0].getSize(); i++) {
                        coreMemory += globalVariablesLayersVec[layerIndex].c_3D[q][p][i] * size_of_element * C;
                    }
                }
            }
        }
        std::string constraintName = "MemoryConstraintCore_" + std::to_string(q);      
        IloConstraint orConstraint(coreMemory <= params.mem_per_core);
        constraints.add(orConstraint);
        orConstraint.setName(constraintName.c_str());
        coreMemory.end();
    }
    return constraints;
}

// Old function
// IloConstraintArray createMemoryConstraintsGlobal(IloEnv env, BoolVarMatrix c, BoolVar3DMatrix c_3D, PlatformParameters& params, int numCores) {
//     IloConstraintArray constraints(env);
//     const int size_of_element = sizeof(float);
//     int C = params.coalesed_block;
//     for ( int q = 0; q < numCores; ++q){
//         for (int p = 0; p < numCores; ++p) {
//             IloExpr coreMemory(env);
//             for ( int i = 0; i < c[0].getSize(); i++) {
//                 coreMemory += c[p][i] * size_of_element * C;
//             }
//             for ( int i = 0; i < c_3D[0][0].getSize(); i++) {
//                 coreMemory += c_3D[q][p][i] * size_of_element * C;
//             }
//             std::string constraintName = "MemoryConstraintCore_" + std::to_string(p);      
//             IloConstraint orConstraint(coreMemory <= params.mem_per_core);
//             coreMemory.end();
//             constraints.add(orConstraint);
//             orConstraint.setName(constraintName.c_str());
//         }
//     }
//     return constraints;
// }

IloConstraintArray createTimeConstraints(IloEnv env, BoolVarMatrix a, BoolVarMatrix c, PlatformParameters& params, const nodeDataMap &node_map, int numCores, int deadline) {
    IloConstraintArray constraints(env);
    int C = params.coalesed_block;
    const int size_of_element = sizeof(float);
    IloExpr prevMemCost(env);
    for (int p = 0; p < numCores; ++p) {
        IloExpr coreDeadline(env);
        for (auto& node : node_map) {
            int nodeIdx = node.first;
            coreDeadline += a[p][nodeIdx] * node.second.computationTime;
        }
        IloExpr memoryCost(env);
        for ( int i = 0; i < c[0].getSize(); i++) {
            memoryCost += c[p][i] * params.cost_mem_op;
            // memoryCost += ((c[p][i] * size_of_element * C) / params.copy_size) * params.copy_cost;
        }
        prevMemCost += memoryCost;
        coreDeadline += prevMemCost;
        std::string constraintName = "ExecutionTimeConstraintCore_" + std::to_string(p);      
        IloConstraint orConstraint(coreDeadline <= deadline);
        constraints.add(orConstraint);
        orConstraint.setName(constraintName.c_str());
        coreDeadline.end();
        memoryCost.end();
    }
    prevMemCost.end();
    return constraints;
}

IloConstraintArray createTimeConstraints3D(IloEnv env, BoolVarMatrix a, BoolVar3DMatrix c_3D, PlatformParameters& params, const nodeDataMap &node_map, int numCores, int deadline) {
    IloConstraintArray constraints(env);
    int C = params.coalesed_block;
    const int size_of_element = sizeof(float);
    IloExpr prevMemCost(env);
    for (int p = 0; p < numCores; ++p) {
        IloExpr coreDeadline(env);
        for (auto& node : node_map) {
            int nodeIdx = node.first;
            coreDeadline += a[p][nodeIdx] * node.second.computationTime;
        }
        IloExpr memoryCost(env);
        for (int i = 0; i < c_3D[0][0].getSize(); ++i) {
            for (int q = 0; q < numCores; ++q) {
                memoryCost += c_3D[p][q][i] * params.cost_mem_op;
            }
        }
        prevMemCost += memoryCost;
        coreDeadline += prevMemCost;
        std::string constraintName = "ExecutionTimeConstraintCore_" + std::to_string(p);      
        IloConstraint orConstraint(coreDeadline <= deadline);
        constraints.add(orConstraint);
        orConstraint.setName(constraintName.c_str());
        coreDeadline.end();
        memoryCost.end();
    }
    prevMemCost.end();
    return constraints;
}

IloConstraintArray createTimeConstraintsGlobal(IloEnv env, const std::vector<GlobalVariablesLayers>& globalVariablesLayersVec, PlatformParameters& params, int numCores, int deadline, IloModel model) {
    IloConstraintArray constraints(env);
    int C = params.coalesed_block;
    const int size_of_element = sizeof(float);

    IloExpr totalExecutionTime(env);

    for (size_t layerIndex = 0; layerIndex < globalVariablesLayersVec.size(); ++layerIndex) {
        const GlobalVariablesLayers& layerVars = globalVariablesLayersVec[layerIndex];
        IloNumVar maxCoreExecutionTime(env, 0, IloInfinity, ILOFLOAT, ("maxCoreExecutionTime_layer_" + std::to_string(layerIndex)).c_str());
        
        IloExpr prevMemCost(env);
        for (int p = 0; p < numCores; ++p) {
            IloExpr executionTime(env);

            for (auto& node : layerVars.node_map) {
                int nodeIdx = node.first;
                executionTime += layerVars.a[p][nodeIdx] * node.second.computationTime;
            }
            IloExpr memoryCost(env);
            if (!layerVars.is3D) {
                for (int i = 0; i < layerVars.c[0].getSize(); ++i) {
                    memoryCost += layerVars.c[p][i] * params.cost_mem_op;
                }
            } else {
                for (int i = 0; i < layerVars.c_3D[0][0].getSize(); ++i) {
                    for (int q = 0; q < numCores; ++q) {
                        memoryCost += layerVars.c_3D[p][q][i] * params.cost_mem_op;
                    }
                }
            }
            prevMemCost += memoryCost;
            executionTime += prevMemCost;
            IloNumVar coreExecutionTime(env, 0, IloInfinity, ILOFLOAT, ("coreExecutionTime_" + std::to_string(p) + "_layer_" + std::to_string(layerIndex)).c_str());
            IloConstraint setExecutionTime(coreExecutionTime == executionTime);
            model.add(setExecutionTime);

            IloConstraint maxConstraint(maxCoreExecutionTime >= coreExecutionTime);
            model.add(maxConstraint);

            executionTime.end();
            memoryCost.end();
        }
        prevMemCost.end();
        totalExecutionTime += maxCoreExecutionTime;
    }

    IloConstraint totalExecutionTimeConstraint(totalExecutionTime <= deadline);
    constraints.add(totalExecutionTimeConstraint);

    totalExecutionTime.end();

    return constraints;
}


// Old function
// IloConstraintArray createTimeConstraintsGlobal(IloEnv env, BoolVarMatrix a_conv, BoolVarMatrix a_pool, BoolVarMatrix c, BoolVar3DMatrix c_3D, PlatformParameters& params, const nodeDataMap &conv_node_map, const nodeDataMap &pool_node_map, int numCores, int deadline, IloModel model) {
//     IloConstraintArray constraints(env);
//     int C = params.coalesed_block;
//     const int size_of_element = sizeof(float);
//     IloNumVarArray convCoreExecutionTimes(env, numCores);
//     for (int p = 0; p < numCores; ++p) {
//         convCoreExecutionTimes[p] = IloNumVar(env, 0, IloInfinity, ILOFLOAT, ("convCoreExecutionTime_" + std::to_string(p)).c_str());
//     }
//     for (int p = 0; p < numCores; ++p) {
//         IloExpr convExecutionTime(env);
//         for (auto& node : conv_node_map) {
//             int nodeIdx = node.first;
//             convExecutionTime += a_conv[p][nodeIdx] * node.second.computationTime;
//         }
//         for (int i = 0; i < c[0].getSize(); i++) {
//             convExecutionTime += c[p][i] * params.cost_mem_op;
//         }
//         IloConstraint setMaxConstraint(convCoreExecutionTimes[p] == convExecutionTime);
//         // setMaxConstraint.setName(("CoreDeadline_" + std::to_string(p)).c_str());
//         model.add(setMaxConstraint);    
//         // Clean up
//         convExecutionTime.end();
//     }
//     IloNumVar maxCoreExecutionTime(env, 0, IloInfinity, ILOFLOAT, "MaxCoreExecutionTime");
//     model.add(IloMaximize(env, maxCoreExecutionTime));
//     for (int p = 0; p < numCores; ++p) {
//         model.add(maxCoreExecutionTime >= convCoreExecutionTimes[p]);
//     } 
//     for (int p = 0; p < numCores; ++p) {
//         IloExpr poolExecutionTime(env);
//         for (int q = 0; q < numCores; ++q) {
//             for (auto& node : pool_node_map) {
//                 int nodeIdx = node.first;
//                 poolExecutionTime += a_pool[p][nodeIdx] * node.second.computationTime;
//             }
//             if (p != q) {
//                 for (int i = 0; i < c_3D[0][0].getSize(); ++i) {
//                     poolExecutionTime += c_3D[p][q][i] * params.cost_mem_op;
//                 }
//             }
//         }
//         IloConstraint deadlineConstraint((poolExecutionTime + maxCoreExecutionTime) <= deadline);
//         constraints.add(deadlineConstraint);
//         poolExecutionTime.end();
//     }
//     return constraints;
// }

IloObjective createObjectiveFunctionCommunications(IloEnv env, BoolVarMatrix a, BoolVarMatrix u, BoolVarMatrix c, PlatformParameters& params, const nodeDataMap &node_map, int numCores) {
    IloExpr objectiveExpr(env);

    for (int p = 0; p < numCores; ++p) {
        int coreSize = u[p].getSize();
        for (int i = 0; i < coreSize; ++i) {
            objectiveExpr += u[p][i];
        }
    }

    IloObjective objective = IloMinimize(env, objectiveExpr);
    objectiveExpr.end();  // Clean up the expression object
    return objective;
}

IloObjective createObjectiveFunctionCommunicationsGlobal(IloEnv env, BoolVarMatrix a_conv, BoolVarMatrix a_pool, BoolVarMatrix u, BoolVar3DMatrix u_3D, BoolVarMatrix c, BoolVar3DMatrix c_3D, PlatformParameters& params, const nodeDataMap &conv_node_map, const nodeDataMap &pool_node_map) {
    IloExpr objectiveExpr(env);

    for (int p = 0; p < params.core_count; ++p) {
        for (int i = 0; i < c[p].getSize(); ++i) {
            objectiveExpr += c[p][i];
        }
    }
    for (int q = 0; q < params.core_count; ++q) {
        for (int p = 0; p < params.core_count; ++p) {
            for (int i = 0; i < c_3D[q][p].getSize(); ++i) {
                objectiveExpr += c_3D[q][p][i];
            }
        }
    }

    IloObjective objective = IloMinimize(env, objectiveExpr);
    objectiveExpr.end();  // Clean up the expression object
    return objective;
}

void createObjectiveFunctionCommunicationGlobal(IloEnv env, const std::vector<GlobalVariablesLayers>& globalVariablesLayersVec, int numCores, IloModel model)
{
    IloExpr minCommunications(env);

    for (size_t layerIndex = 0; layerIndex < globalVariablesLayersVec.size(); ++layerIndex) {
        const GlobalVariablesLayers& layerVars = globalVariablesLayersVec[layerIndex];

        for (int p = 0; p < numCores; ++p) {

            if (!layerVars.is3D) {
                for (int i = 0; i < layerVars.c[0].getSize(); ++i) {
                    minCommunications += layerVars.c[p][i];
                }
            } else {
                for (int i = 0; i < layerVars.c_3D[0][0].getSize(); ++i) {
                    for (int q = 0; q < numCores; ++q) {
                        minCommunications += layerVars.c_3D[p][q][i];
                    }
                }
            }

        }

    }
        model.add(IloMinimize(env, minCommunications));

}

void createObjectiveFunctionTime3D(IloEnv env, BoolVarMatrix a, BoolVar3DMatrix c_3D, PlatformParameters& params, const nodeDataMap &node_map, int numCores, IloModel model) {
    IloNumVarArray coreExecutionTimes(env, numCores);
    for (int p = 0; p < numCores; ++p) {
        coreExecutionTimes[p] = IloNumVar(env, 0, IloInfinity, ILOFLOAT, ("coreExecutionTime_" + std::to_string(p)).c_str());
    }

    // Loop through each core to calculate the core deadline and add constraints
    for (int p = 0; p < numCores; ++p) {
        IloExpr coreDeadline(env);

        // Accumulate computation times
        for (auto& node : node_map) {
            int nodeIdx = node.first;
            coreDeadline += a[p][nodeIdx] * node.second.computationTime;
        }

        for (int q = 0; q < params.core_count; ++q) {
            for (int i = 0; i < c_3D[p][q].getSize(); ++i) {
                if ( q != p) {
                    coreDeadline += c_3D[q][p][i] * params.cost_mem_op;
                }
            }
        }

        // Create a constraint for the core deadline and name it
        IloConstraint coreDeadlineConstraint(coreExecutionTimes[p] == coreDeadline);
        coreDeadlineConstraint.setName(("CoreDeadline_" + std::to_string(p)).c_str());
        model.add(coreDeadlineConstraint);
        
        // Clean up
        coreDeadline.end();
    }

    // Define the objective function to minimize the maximum of core execution times
    IloNumVar maxCoreExecutionTime(env, 0, IloInfinity, ILOFLOAT, "MaxCoreExecutionTime");
    model.add(IloMinimize(env, maxCoreExecutionTime));a[0].getSize();

    for (int p = 0; p < numCores; ++p) {
        model.add(maxCoreExecutionTime >= coreExecutionTimes[p]);
    }
    
    return;
}

void createObjectiveFunctionTime(IloEnv env, BoolVarMatrix a, BoolVarMatrix u, BoolVarMatrix c, PlatformParameters& params, const nodeDataMap &node_map, int numCores, IloModel model) {
    IloNumVarArray coreExecutionTimes(env, numCores);
    for (int p = 0; p < numCores; ++p) {
        coreExecutionTimes[p] = IloNumVar(env, 0, IloInfinity, ILOFLOAT, ("coreExecutionTime_" + std::to_string(p)).c_str());
    }

    // Loop through each core to calculate the core deadline and add constraints
    for (int p = 0; p < numCores; ++p) {
        IloExpr coreDeadline(env);

        // Accumulate computation times
        for (auto& node : node_map) {
            int nodeIdx = node.first;
            coreDeadline += a[p][nodeIdx] * node.second.computationTime;
        }

        // Accumulate memory operation costs
        for (int i = 0; i < c[p].getSize(); ++i) {
            coreDeadline += c[p][i] * params.cost_mem_op;
        }

        // Create a constraint for the core deadline and name it
        IloConstraint coreDeadlineConstraint(coreExecutionTimes[p] == coreDeadline);
        coreDeadlineConstraint.setName(("CoreDeadline_" + std::to_string(p)).c_str());
        model.add(coreDeadlineConstraint);
        
        // Clean up
        coreDeadline.end();
    }

    // Define the objective function to minimize the maximum of core execution times
    IloNumVar maxCoreExecutionTime(env, 0, IloInfinity, ILOFLOAT, "MaxCoreExecutionTime");
    model.add(IloMinimize(env, maxCoreExecutionTime));

    for (int p = 0; p < numCores; ++p) {
        model.add(maxCoreExecutionTime >= coreExecutionTimes[p]);
    }
    
    return;
}