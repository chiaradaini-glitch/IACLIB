#include "../inc/global_opt.hpp"
#include "../inc/print.hpp"

OptimisationResult globalOptimisation(CNN *cnn, PlatformParameters& params, DATA3D *image, const int deadline, const int timeoutSeconds, int granularity) {
    OptimisationResult opt_result;
    opt_result.status = SUCCESS;
    opt_result.layer = cnn->layers;
    opt_result.executionTime = 0;
    DATA3D *input = image;
    DATA3D output;
    std::vector<GlobalVariablesLayers> globalVariablesLayersVec;
    int numCores = params.core_count;

    IloEnv env;
    try {
        IloModel model(env);
        IloCplex cplex(model);
        IloConstraintArray allConstraints(env);

    while (NULL != opt_result.layer && SUCCESS == opt_result.status && opt_result.layer->type != FC) {
        std::vector<Node> Nodes_list = createNodesGranularity(input, opt_result.layer, params, granularity);
        int Pixels = input->shape.depth * input->shape.height * input->shape.width;
        int numGroupedPixels = std::ceil(Pixels / (double)granularity);
        nodeDataMap node_map = node_translation(Nodes_list, Pixels);
        /* This if statement identifies the first layer.
        The first layer has a BoolVarMatrix 'u' and a BoolVarMatrix 'c',
        because the memory copy occurs between RAM and SPRAM. */
        if (opt_result.layer->bottom == NULL) {
            // Variables Creation
            // for (const auto& node : Nodes_list) {
            //     node.display();
            // }

            BoolVarMatrix a = createAVars(env, Nodes_list, numCores);
            BoolVarMatrix u = createUVars(env, numCores, Pixels);
            BoolVarMatrix c = createCVars(env, numCores, Pixels, params);

            // Constraints Creation
            IloConstraintArray FirstLayerNodeAssignment = createNodeAssignmentConstraints(env, a, numCores, granularity);
            IloConstraintArray FirstLayerPixelsAssignement = createPixelAssignmentConstraints(env, a, u, node_map, numCores, Pixels);            
            IloConstraintArray FirstLayerCoalescedBlocksAssignement = createCoalescedBlockConstraints(env, a, u, c, node_map, params, numCores, Pixels);

            GlobalVariablesLayers newVars;
            newVars.a = a;
            newVars.u = u;
            newVars.c = c;
            newVars.is3D = false;
            newVars.node_map = node_map;

            // Add the instance to the vector
            globalVariablesLayersVec.push_back(newVars);

            // Add constraints to the model
            allConstraints.add(FirstLayerNodeAssignment);
            allConstraints.add(FirstLayerPixelsAssignement);
            allConstraints.add(FirstLayerCoalescedBlocksAssignement);

        /* This if statement identifies the hideen layers.
        The hidden layers have a BoolVar3DMatrix 'u' and a BoolVar3DMatrix 'c',
        because the memory copy occurs between SPRAM and SPRAM of the different cores. */
        } else {
            // Variables Creation
            // for (const auto& node : Nodes_list) {
            //     node.display();
            // }
            BoolVarMatrix a_previous = globalVariablesLayersVec[globalVariablesLayersVec.size() - 1].a;
            BoolVarMatrix a = createAVars(env, Nodes_list, numCores);
            BoolVar3DMatrix u_3D = createUVars3D(env, numCores, Pixels);
            BoolVar3DMatrix c_3D = createCVars3D(env, numCores, Pixels, params);

            // Constraints Creation
            IloConstraintArray hiddenLayerNodeAssignment = createNodeAssignmentConstraints(env, a, numCores, granularity);
            IloConstraintArray hiddenLayerPixelAssignements = create3DPixelAssignmentConstraintsGlobal(env, a_previous, a, u_3D, node_map, numCores, Pixels, granularity);
            IloConstraintArray hiddenLayerCoalescedBlockAssignements = create3DCoalescedBlockConstraints(env, a, u_3D, c_3D, node_map, params, numCores, Pixels);

            GlobalVariablesLayers newVars;
            newVars.a = a;
            newVars.u_3D = u_3D;
            newVars.c_3D = c_3D;
            newVars.is3D = true;
            newVars.node_map = node_map;

            if (opt_result.layer->top->type == FC) {
                newVars.isLast = true;
            } else {
                newVars.isLast = false;
            }
            // Add the instance to the vector
            globalVariablesLayersVec.push_back(newVars);

            // Add constraints to the model
            allConstraints.add(hiddenLayerNodeAssignment);
            allConstraints.add(hiddenLayerPixelAssignements);
            allConstraints.add(hiddenLayerCoalescedBlockAssignements);

        }
        initialize_DATA3D(
            &output,
            opt_result.layer->data.shape.width,
            opt_result.layer->data.shape.height,
            opt_result.layer->data.shape.depth
        );
        input = &output;

        opt_result.layer = opt_result.layer->top;
    }

        IloConstraintArray memoryConstraints = createMemoryConstraintsGlobal(env, globalVariablesLayersVec, params, numCores);
        IloConstraintArray timeConstraints = createTimeConstraintsGlobal(env, globalVariablesLayersVec, params, numCores, deadline, model);
        allConstraints.add(memoryConstraints);
        allConstraints.add(timeConstraints);

        model.add(allConstraints);

        // createObjectiveFunctionCommunicationGlobal(env, globalVariablesLayersVec, numCores, model);

        // Set the time limit
        cplex.setParam(IloCplex::Param::TimeLimit, timeoutSeconds);

        // cplex.setParam(IloCplex::Param::WorkMem, 4096);

        // cplex.setParam(IloCplex::Param::MIP::Strategy::File, 3);

        // // cplex.setParam(IloCplex::Param::MIP::Strategy::HeuristicFreq, 10);  // Run heuristic every 10 nodes
        // // cplex.setParam(IloCplex::Param::MIP::Tolerances::MIPGap, 0.05);    // Set acceptable optimality gap

        // cplex.setParam(IloCplex::NodeFileInd, 2);
        
        // cplex.setParam(IloCplex::MIPDisplay, 4);
        cplex.setParam(IloCplex::Param::MIP::Limits::Nodes, 1000); // Stop after 1000 nodes
        cplex.setParam(IloCplex::Param::Simplex::Limits::Iterations, 5000); // Limit to 5000 iterations
        cplex.setParam(IloCplex::Param::MIP::Tolerances::MIPGap, 0.01); // Stop when gap is <= 1%

        // Solve the model
        cplex.setOut(env.getNullStream());
        // cplex.exportModel("obj.lp");

        if (cplex.solve()) {
                opt_result.executionTime  = getMaxExecutionTimeGlobal(env, globalVariablesLayersVec, params, numCores, deadline, cplex);
                for ( int j = 0; j < globalVariablesLayersVec.size(); j ++){
                    if (globalVariablesLayersVec[j].is3D) {
                        opt_result.c += countOnesInC3D(globalVariablesLayersVec[j].c_3D, cplex, numCores);
                        // printValuesC3D(globalVariablesLayersVec[j].c_3D, cplex, numCores);
                        // printValuesA(globalVariablesLayersVec[j].a, cplex, numCores);
                    } else {
                        opt_result.c += countOnesInC(globalVariablesLayersVec[j].c, cplex, numCores);
                        // printValuesC(globalVariablesLayersVec[j].c, cplex, numCores);
                        // printValuesA(globalVariablesLayersVec[j].a, cplex, numCores);
                    }
                }
        } else {
            IloNumArray prefs(env, allConstraints.getSize());
            switch (cplex.getCplexStatus())
            {
                case IloCplex::CplexStatus::AbortTimeLim:
                    std::cout << "CPLEX TIMEOUT" << std::endl;
                    opt_result.status = TIMEOUT;
                    break;
                case IloCplex::CplexStatus::Infeasible:
                    opt_result.status = INFEASIBLE;
                    break;
                case IloCplex::CplexStatus::ConflictAbortContradiction:
                case IloCplex::CplexStatus::ConflictAbortDetTimeLim:
                case IloCplex::CplexStatus::ConflictAbortItLim:
                case IloCplex::CplexStatus::ConflictAbortMemLim:
                case IloCplex::CplexStatus::ConflictAbortNodeLim:
                case IloCplex::CplexStatus::ConflictAbortObjLim:
                case IloCplex::CplexStatus::ConflictAbortTimeLim:
                case IloCplex::CplexStatus::ConflictAbortUser:
                case IloCplex::CplexStatus::ConflictFeasible:
                case IloCplex::CplexStatus::ConflictMinimal:
                    if (cplex.refineConflict(allConstraints, prefs)) {
                        std::cout << "Conflict Detected XXXXX" << std::endl;
                        cplex.writeConflict("conflict.txt");
                    }
                    opt_result.status = CONFLICT;
                    break;
                default:
                    opt_result.status = UNKNOWN;
                    break;
            }
        }            
        // double elapsedTime = cplex.getTime();
        // env.out() << "Elapsed time = " << elapsedTime << " seconds" << std::endl;

    } catch (IloException& e) {
        std::cerr << "Error: " << e << std::endl;
    }
    env.end();

    return opt_result;
}
