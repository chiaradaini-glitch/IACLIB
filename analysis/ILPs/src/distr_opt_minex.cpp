#include "../inc/distr_opt_minex.hpp"
#include "../inc/print.hpp"

std::tuple<Status, int, int, VariablesHiddenLayers> optimizerMinExTimeRAMtoSPRAM(PlatformParameters& params, DATA3D *input, const std::vector<Node>& node_list, int timeout, int granularity, VariablesHiddenLayers variablesUpdate) {
    IloEnv env;
    Status status = SUCCESS;
    int maxExecutionTime = 0;
    int mem_copy = 0;
    try {
        IloModel model(env);
        IloCplex cplex(model);

        // Data
        int numNodes = node_list.size();
        int numCores = params.core_count;
        int pixels = input->shape.depth * input->shape.height * input->shape.width;

        nodeDataMap node_map = node_translation(node_list, pixels);

        // Create variables
        BoolVarMatrix a = createAVars(env, node_list, numCores);
        BoolVarMatrix u = createUVars(env, numCores, pixels);
        BoolVarMatrix c = createCVars(env, numCores, pixels, params);
        
        // Create constraints
        IloConstraintArray allConstraints(env);
        IloConstraintArray nodeAssignments = createNodeAssignmentConstraints(env, a, numCores, granularity);
        IloConstraintArray pixelAssignements = createPixelAssignmentConstraints(env, a, u, node_map, numCores, pixels);
        IloConstraintArray coalescedBlockAssignements = createCoalescedBlockConstraints(env, a, u, c, node_map, params, numCores, pixels);
        IloConstraintArray memoryConstraints = createMemoryConstraints(env, a, c, params, numCores);

        // Objective function
        createObjectiveFunctionTime(env, a, u, c, params, node_map, numCores, model);
        // createObjectiveFunctionCommunications(env, a, u, c, params, node_map, numCores);

        // Add constraints to the model
        allConstraints.add(nodeAssignments);
        allConstraints.add(pixelAssignements);
        allConstraints.add(coalescedBlockAssignements);
        allConstraints.add(memoryConstraints);
        model.add(allConstraints);

        // Set the time limit
        cplex.setParam(IloCplex::Param::TimeLimit, timeout);
        cplex.setParam(IloCplex::Param::MIP::Limits::Nodes, 1000); // Stop after 1000 nodes
        cplex.setParam(IloCplex::Param::Simplex::Limits::Iterations, 5000); // Limit to 5000 iterations
        cplex.setParam(IloCplex::Param::MIP::Tolerances::MIPGap, 0.01); // Stop when gap is <= 1%

        // Solve the model
        cplex.setOut(env.getNullStream());
        // cplex.exportModel("obj.lp");

        if (cplex.solve()) {
            maxExecutionTime = cplex.getObjValue();
            mem_copy = countOnesInC(c, cplex, numCores);
            variablesUpdate.a = convertToBoolMatrix(a, cplex);
            variablesUpdate.u = convertToBoolMatrix(u, cplex);
            variablesUpdate.c = convertToBoolMatrix(c, cplex);
            variablesUpdate.node_map = node_map;
            variablesUpdate.is3D = false;
        } else {
            IloNumArray prefs(env, allConstraints.getSize());
            switch (cplex.getCplexStatus())
            {
                case IloCplex::CplexStatus::AbortTimeLim:
                    std::cout << "CPLEX TIMEOUT" << std::endl;
                    status = TIMEOUT;
                    break;
                case IloCplex::CplexStatus::Infeasible:
                    status = INFEASIBLE;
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
                    status = CONFLICT;
                    break;
                default:
                    status = UNKNOWN;
                    break;
            }
        }            
        // double elapsedTime = cplex.getTime();
        // env.out() << "Elapsed time = " << elapsedTime << " seconds" << std::endl;

    } catch (IloException& e) {
        std::cerr << "Error: " << e << std::endl;
    }
    env.end();

    return std::make_tuple(status, maxExecutionTime, mem_copy, variablesUpdate);
}

std::tuple<Status, int, int, VariablesHiddenLayers> optimizerMinExTimeSPRAMtoSPRAM(PlatformParameters& params, DATA3D *input, const std::vector<Node>& node_list, int timeout, int granularity, VariablesHiddenLayers variables_previous) {
    IloEnv env;
    Status status = SUCCESS;
    int maxExecutionTime = 0;
    int mem_copy = 0;
    VariablesHiddenLayers var;
    try {
        IloModel model(env);
        IloCplex cplex(model);

        // Data
        int numNodes = node_list.size();
        int numCores = params.core_count;
        int pixels = input->shape.depth * input->shape.height * input->shape.width;

        nodeDataMap node_map = node_translation(node_list, pixels);

        // Create variables
        BoolVarMatrix a = createAVars(env, node_list, numCores);
        BoolVar3DMatrix u_3D = createUVars3D(env, numCores, pixels);
        BoolVar3DMatrix c_3D = createCVars3D(env, numCores, pixels, params);

        // Create constraints
        IloConstraintArray allConstraints(env);

        IloConstraintArray nodeAssignments = createNodeAssignmentConstraints(env, a, numCores, granularity);
        IloConstraintArray hiddenLayerPixelAssignements = create3DPixelAssignmentConstraints(env, variables_previous.a, a, u_3D, node_map, numCores, pixels, granularity);
        IloConstraintArray hiddenLayerCoalescedBlockAssignements = create3DCoalescedBlockConstraints(env, a, u_3D, c_3D, node_map, params, numCores, pixels);
        IloConstraintArray memoryConstraints3D = createMemoryConstraints3D(env, a, c_3D, params, numCores);

        // Objective function
        createObjectiveFunctionTime3D(env, a, c_3D, params, node_map, numCores, model);

        // Add constraints to the model
        allConstraints.add(nodeAssignments);
        allConstraints.add(hiddenLayerPixelAssignements);
        allConstraints.add(hiddenLayerCoalescedBlockAssignements);
        allConstraints.add(memoryConstraints3D);
        model.add(allConstraints);

        // Set the time limit
        cplex.setParam(IloCplex::Param::TimeLimit, timeout);
        cplex.setParam(IloCplex::Param::MIP::Limits::Nodes, 1000); // Stop after 1000 nodes
        cplex.setParam(IloCplex::Param::Simplex::Limits::Iterations, 5000); // Limit to 5000 iterations
        cplex.setParam(IloCplex::Param::MIP::Tolerances::MIPGap, 0.01); // Stop when gap is <= 1%

        // Solve the model
        cplex.setOut(env.getNullStream());
        // cplex.exportModel("obj.lp");

        if (cplex.solve()) {
            maxExecutionTime = cplex.getObjValue();
            mem_copy = countOnesInC(a, cplex, numCores);
            var.a = convertToBoolMatrix(a, cplex);
            var.u_3D = convertToBoolMatrix3D(u_3D, cplex);
            var.c_3D = convertToBoolMatrix3D(c_3D, cplex);
            var.node_map = node_map;
            var.is3D = true;
        } else {
            IloNumArray prefs(env, allConstraints.getSize());
            switch (cplex.getCplexStatus())
            {
                case IloCplex::CplexStatus::AbortTimeLim:
                    std::cout << "CPLEX TIMEOUT" << std::endl;
                    status = TIMEOUT;
                    break;
                case IloCplex::CplexStatus::Infeasible:
                    status = INFEASIBLE;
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
                    status = CONFLICT;
                    break;
                default:
                    status = UNKNOWN;
                    break;
            }
        }            
        // double elapsedTime = cplex.getTime();
        // env.out() << "Elapsed time = " << elapsedTime << " seconds" << std::endl;

    } catch (IloException& e) {
        std::cerr << "Error: " << e << std::endl;
    }
    env.end();

    return std::make_tuple(status, maxExecutionTime, mem_copy, var);
}

std::tuple<Status, int, int, VariablesHiddenLayers> optimizerDeadline(PlatformParameters& params, DATA3D *input, const std::vector<Node>& node_list, int convExecutionTime, const int global_deadline, int timeout, int granularity, VariablesHiddenLayers variables_previous) {
    IloEnv env;
    Status status = SUCCESS;
    int deadline = global_deadline - convExecutionTime;
    int maxExecutionTime = 0;
    int mem_copy = 0;
    VariablesHiddenLayers var;

    try {
        IloModel model(env);
        IloCplex cplex(model);

        // Data
        int numNodes = node_list.size();
        int numCores = params.core_count;
        int pixels = input->shape.depth * input->shape.height * input->shape.width;
        nodeDataMap node_map = node_translation(node_list, pixels);

        // Create variables
        BoolVarMatrix a = createAVars(env, node_list, numCores);
        BoolVar3DMatrix u_3D = createUVars3D(env, numCores, pixels);
        BoolVar3DMatrix c_3D = createCVars3D(env, numCores, pixels, params);

        IloConstraintArray allConstraints(env);

        // Create constraints
        IloConstraintArray nodeAssignments = createNodeAssignmentConstraints(env, a, numCores, granularity);
        IloConstraintArray hiddenLayerPixelAssignements = create3DPixelAssignmentConstraints(env, variables_previous.a, a, u_3D, node_map, numCores, pixels, granularity);
        IloConstraintArray hiddenLayerCoalescedBlockAssignements = create3DCoalescedBlockConstraints(env, a, u_3D, c_3D, node_map, params, numCores, pixels);
        IloConstraintArray memoryConstraints3D = createMemoryConstraints3D(env, a, c_3D, params, numCores);

        IloConstraintArray deadlineConstraints = createTimeConstraints3D(env, a, c_3D, params, node_map, numCores, deadline);
        
        // Add constraints to the model
        allConstraints.add(nodeAssignments);
        allConstraints.add(hiddenLayerPixelAssignements);
        allConstraints.add(hiddenLayerCoalescedBlockAssignements);
        allConstraints.add(memoryConstraints3D);
        allConstraints.add(deadlineConstraints);
        model.add(allConstraints);

        // Set the time limit
        cplex.setParam(IloCplex::Param::TimeLimit, timeout);
        cplex.setParam(IloCplex::Param::MIP::Limits::Nodes, 1000); // Stop after 1000 nodes
        cplex.setParam(IloCplex::Param::Simplex::Limits::Iterations, 5000); // Limit to 5000 iterations
        cplex.setParam(IloCplex::Param::MIP::Tolerances::MIPGap, 0.01); // Stop when gap is <= 1%

        // Solve the model
        cplex.setOut(env.getNullStream());
        // cplex.exportModel("obj.lp");

        if (cplex.solve()) {
            maxExecutionTime = getMaxExecutionTime3D(cplex, a, c_3D, numCores, params, node_map);
            mem_copy = countOnesInC(a, cplex, numCores);
            var.a = convertToBoolMatrix(a, cplex);
            var.u_3D = convertToBoolMatrix3D(u_3D, cplex);
            var.c_3D = convertToBoolMatrix3D(c_3D, cplex);
            var.node_map = node_map;
            var.is3D = true;
        } else {
            IloNumArray prefs(env, allConstraints.getSize());
            switch (cplex.getCplexStatus())
            {
                case IloCplex::CplexStatus::AbortTimeLim:
                    std::cout << "CPLEX TIMEOUT" << std::endl;
                    status = TIMEOUT;
                    break;
                case IloCplex::CplexStatus::Infeasible:
                    status = INFEASIBLE;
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
                    status = CONFLICT;
                    break;
                default:
                    status = UNKNOWN;
                    break;
            }
        }            
        // double elapsedTime = cplex.getTime();
        // env.out() << "Elapsed time = " << elapsedTime << " seconds" << std::endl;

    }
    catch (IloException& e) {
        std::cerr << "Error: " << e << std::endl;
    }
    env.end();

    return std::make_tuple(status, maxExecutionTime, mem_copy, var);
}

OptimisationResult distributedOptimisationMinExTime(CNN *cnn, PlatformParameters& params, DATA3D *image, const int deadline, const int timeoutSeconds, int granularity) {
    OptimisationResult opt_result;
    opt_result.status = SUCCESS;
    opt_result.layer = cnn->layers;
    opt_result.executionTime = 0;
    DATA3D *input = image;
    DATA3D output;
    int total_execution = 0;
    std::vector<VariablesHiddenLayers> variablesLayersVec;

    while (NULL != opt_result.layer && SUCCESS == opt_result.status && opt_result.layer->type != FC) {
        std::vector<Node> Nodes_list = createNodesGranularity(input, opt_result.layer, params, granularity);
        // for (const auto& node : Nodes_list) {
        //     node.display();
        // }
        std::tuple<Status, int, int, VariablesHiddenLayers> result;
        int Pixels = input->shape.depth * input->shape.height * input->shape.width;
        int numGroupedPixels = std::ceil(Pixels / (double)granularity);

        /* This if statement identifies all layers from the first layer up to (but not including)
        the second last layer before the FC layer.
        The objective function for these layers is the minimization of execution time. */
        if (opt_result.layer->top->type != FC) {
            // If the bottom layer is NULL, this indicates the first layer in the network.
            // For the first layer, the data is initially in RAM, and we need to copy it to SPRAM.
            if (opt_result.layer->bottom == NULL) {
                VariablesHiddenLayers emptyVariableLayers;
                result = optimizerMinExTimeRAMtoSPRAM(params, input, Nodes_list, timeoutSeconds, granularity, emptyVariableLayers);
            } else {
                // For all other layers (after the first), the data transfer is from SPRAM to SPRAM,
                // indicating that the data has already been transferred into SPRAM by the previous layer.
                result = optimizerMinExTimeSPRAMtoSPRAM(params, input, Nodes_list, timeoutSeconds, granularity, variablesLayersVec.back());
            }
        /* This if statement identifies the last layer before the FC layer.
        This layer execution time has to respect the global deadline of the network. */
        } else {
            result = optimizerDeadline(params, input, Nodes_list, opt_result.executionTime, deadline, timeoutSeconds, granularity, variablesLayersVec.back());
        }
        // opt_result.executionTime += std::get<1>(result);
        // opt_result.status = std::get<0>(result);
        // opt_result.c += std::get<2>(result);
        opt_result.executionTime += std::get<1>(result);
        opt_result.status = std::get<0>(result);
        opt_result.c += std::get<2>(result);
        VariablesHiddenLayers &layerVars = std::get<3>(result);
        layerVars.layer = opt_result.layer;
        variablesLayersVec.push_back(layerVars);
        std::cout << "Execution time for layer " << opt_result.layer->name 
              << ": " << std::get<1>(result) << std::endl;
        std::cout << "Status time for layer " << opt_result.layer->name 
              << ": " << opt_result.status << std::endl;

        initialize_DATA3D(
            &output,
            opt_result.layer->data.shape.width,
            opt_result.layer->data.shape.height,
            opt_result.layer->data.shape.depth
        );

        total_execution += std::get<1>(result);
        input = &output;
        std::cout << "Total Execution = " << total_execution << " ms" << std::endl;
        if (total_execution > deadline){
            std::cout << "!!!!EXECUTION TIME > DEADLINE!!!!" << std::endl;
        }
        opt_result.layer = opt_result.layer->top;

        std::cout << std::endl;    
        }

    opt_result.variablesLayersVec = variablesLayersVec;

    return opt_result;
}