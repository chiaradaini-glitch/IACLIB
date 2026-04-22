#include "../inc/distr_opt_minex_batch.hpp"
#include "../inc/print.hpp"

std::tuple<Status, int, int, VariablesHiddenLayers> optimizerMinExTimeRAMtoSPRAM_batch(PlatformParameters& params, DATA3D *input, const std::vector<Node>& node_list, int timeout, VariablesHiddenLayers variablesUpdate, std::vector<ImageBatch> batches, int deadline) {
    IloEnv env;
    Status status = SUCCESS;
    int maxExecutionTime = 0;
    int mem_copy = 0;
    int granularity = 1;

    try {
        IloModel model(env);
        IloCplex cplex(model);

        // Data
        int numNodes = node_list.size();
        int numCores = params.core_count;
        int pixels = input->shape.depth * input->shape.height * input->shape.width;

        nodeDataMap node_map = node_translation(node_list, pixels);
        std::vector<CoalescedBlock> coalescedBlocks = createCoalescedBlocks(input->shape.height*input->shape.depth*input->shape.width, params.coalesed_block);

        // Create variables
        BoolVarMatrix a = createAVars(env, node_list, numCores);
        BoolVarMatrix u_batch = createUVars_batch(env, numCores, batches);
        BoolVarMatrix c_batch = createCVars(env, numCores, pixels, params);

        // Create constraints
        IloConstraintArray allConstraints(env);
        IloConstraintArray nodeAssignments = createNodeAssignmentConstraints(env, a, numCores, granularity);
        IloConstraintArray batchAssignments = createBatchAssignmentConstraints(env, a, u_batch, node_map, numCores, batches);
        IloConstraintArray coalescedBlockAssignements_batch = createCoalescedBlockConstraintsBatch(env, a, u_batch, c_batch, node_map, params, numCores, batches);
        IloConstraintArray memoryConstraints = createMemoryConstraints(env, a, c_batch, params, numCores);
        IloConstraintArray deadlineConstraints = createTimeConstraints(env, a, c_batch, params, node_map, numCores, deadline);

        // Objective function
        // createObjectiveFunctionTime(env, a, u_batch, c_batch, params, node_map, numCores, model);
        createObjectiveFunctionCommunications(env, a, u_batch, c_batch, params, node_map, numCores);

        // Add constraints to the model
        allConstraints.add(nodeAssignments);
        allConstraints.add(batchAssignments);
        allConstraints.add(coalescedBlockAssignements_batch);
        allConstraints.add(memoryConstraints);
        allConstraints.add(deadlineConstraints);
        model.add(allConstraints);

        // Set the optimization limits
        cplex.setParam(IloCplex::Param::TimeLimit, timeout);
        cplex.setParam(IloCplex::Param::MIP::Limits::Nodes, 5000); // Stop after 1000 nodes
        cplex.setParam(IloCplex::Param::Simplex::Limits::Iterations, 10000); // Limit to 5000 iterations
        // cplex.setParam(IloCplex::Param::MIP::Tolerances::MIPGap, 0.01); // Stop when gap is <= 1%

        // Solve the model
        cplex.setOut(env.getNullStream());
        // cplex.exportModel("obj.lp");

        if (cplex.solve()) {
            // printSolutionConv(cplex, a, c_batch, numCores, params, node_map, deadline);
            // printValuesA(a, cplex, numCores);
            // printValuesU(u_batch, cplex, numCores);
            // reconstructAndPrintUMatrix(u_batch, cplex, numCores, batches, input->shape.height, input->shape.width, input->shape.depth);
            // printValuesC(c_batch, cplex, numCores);
            // maxExecutionTime = cplex.getObjValue();
            maxExecutionTime = getMaxExecutionTime(cplex, a, c_batch, numCores, params, node_map);
            // mem_copy = countOnesInC(c_batch, cplex, numCores);
            variablesUpdate.a = convertToBoolMatrix(a, cplex);
            variablesUpdate.u = convertToBoolMatrix(u_batch, cplex);
            variablesUpdate.c = convertToBoolMatrix(c_batch, cplex);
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

std::tuple<Status, int, int, VariablesHiddenLayers> optimizerMinExTimeSPRAMtoSPRAM_batch(PlatformParameters& params, DATA3D *input, const std::vector<Node>& node_list, int timeout, VariablesHiddenLayers variables_previous, std::vector<ImageBatch> batches) {
    IloEnv env;
    Status status = SUCCESS;
    int maxExecutionTime = 0;
    int mem_copy = 0;
    int granularity = 1;
    VariablesHiddenLayers var;
    try {
        IloModel model(env);
        IloCplex cplex(model);

        // Data
        int numNodes = node_list.size();
        int numCores = params.core_count;
        int pixels = input->shape.depth * input->shape.height * input->shape.width;
        // std::cerr << "Input heigh: " << input->shape.height << ", input width: " << input->shape.width << ", input width: " << input->shape.depth << std::endl;
        // for (const auto& batch : batches) {
        //     batch.print();
        // }
        nodeDataMap node_map = node_translation(node_list, pixels);

        // Create variables
        BoolVarMatrix a = createAVars(env, node_list, numCores);
        BoolVar3DMatrix u_3D = createUVars3D(env, numCores, input->shape.height*input->shape.depth);
        BoolVar3DMatrix c_batch = createCVars3D(env, numCores, pixels, params);

        // Create constraints
        IloConstraintArray allConstraints(env);

        IloConstraintArray nodeAssignments = createNodeAssignmentConstraints(env, a, numCores, granularity);
        IloConstraintArray pixelCopyBetweenSPRAMs = createCopyBetweenSPRAMConstraintsBatch(env, variables_previous.a, a, u_3D, node_map, numCores, batches);
        IloConstraintArray hiddenLayerCoalescedBlockAssignements = create3DCoalescedBlockConstraintsBatch(env, a, u_3D, c_batch, node_map, params, numCores, batches);
        IloConstraintArray memoryConstraints3D = createMemoryConstraints3D(env, a, c_batch, params, numCores);

        // Objective function
        createObjectiveFunctionTime3D(env, a, c_batch, params, node_map, numCores, model);

        // Add constraints to the model
        allConstraints.add(nodeAssignments);
        allConstraints.add(pixelCopyBetweenSPRAMs);
        allConstraints.add(hiddenLayerCoalescedBlockAssignements);
        allConstraints.add(memoryConstraints3D);
        model.add(allConstraints);

        // Set the optimization limits
        cplex.setParam(IloCplex::Param::TimeLimit, timeout);
        cplex.setParam(IloCplex::Param::MIP::Limits::Nodes, 5000); // Stop after 1000 nodes
        cplex.setParam(IloCplex::Param::Simplex::Limits::Iterations, 10000); // Limit to 5000 iterations
        // cplex.setParam(IloCplex::Param::MIP::Tolerances::MIPGap, 0.01); // Stop when gap is <= 1%

        // Solve the model
        cplex.setOut(env.getNullStream());
        // cplex.exportModel("obj_2.lp");

        if (cplex.solve()) {
            // printValuesA(a, cplex, numCores);
            // printValuesU3D(u_3D, cplex, numCores);
            // printValuesC3D(c_batch, cplex, numCores);
            // maxExecutionTime = getMaxExecutionTime3D(cplex, a, c_batch, numCores, params, node_map);
            maxExecutionTime = cplex.getObjValue();
            var.a = convertToBoolMatrix(a, cplex);
            var.u_3D = convertToBoolMatrix3D(u_3D, cplex);
            var.c_3D = convertToBoolMatrix3D(c_batch, cplex);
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

std::tuple<Status, int, int, VariablesHiddenLayers> optimizerDeadline_batch(PlatformParameters& params, DATA3D *input, const std::vector<Node>& node_list, int convExecutionTime, const int global_deadline, int timeout, VariablesHiddenLayers variables_previous, std::vector<ImageBatch> batches) {
    IloEnv env;
    Status status = SUCCESS;
    int deadline = global_deadline - convExecutionTime;
    int maxExecutionTime = 0;
    int mem_copy = 0;
    VariablesHiddenLayers var;
    int granularity = 1;

    try {
        IloModel model(env);
        IloCplex cplex(model);
        
        // Data
        int numNodes = node_list.size();
        int numCores = params.core_count;
        int pixels = input->shape.depth * input->shape.height * input->shape.width;
        // std::cerr << "Input heigh: " << input->shape.height << ", input width: " << input->shape.width << ", input width: " << input->shape.depth << std::endl;
        // for (const auto& batch : batches) {
        //     batch.print();
        // }
        nodeDataMap node_map = node_translation(node_list, pixels);

        // Create variables
        BoolVarMatrix a = createAVars(env, node_list, numCores);
        BoolVar3DMatrix u_3D = createUVars3D(env, numCores, input->shape.height*input->shape.depth);
        BoolVar3DMatrix c_batch = createCVars3D(env, numCores, pixels, params);

        // Create constraints
        IloConstraintArray allConstraints(env);

        IloConstraintArray nodeAssignments = createNodeAssignmentConstraints(env, a, numCores, granularity);
        IloConstraintArray pixelCopyBetweenSPRAMs = createCopyBetweenSPRAMConstraintsBatch(env, variables_previous.a, a, u_3D, node_map, numCores, batches);
        IloConstraintArray hiddenLayerCoalescedBlockAssignements = create3DCoalescedBlockConstraintsBatch(env, a, u_3D, c_batch, node_map, params, numCores, batches);
        IloConstraintArray memoryConstraints3D = createMemoryConstraints3D(env, a, c_batch, params, numCores);

        IloConstraintArray deadlineConstraints = createTimeConstraints3D(env, a, c_batch, params, node_map, numCores, deadline);

        // Add constraints to the model
        allConstraints.add(nodeAssignments);
        allConstraints.add(pixelCopyBetweenSPRAMs);
        allConstraints.add(hiddenLayerCoalescedBlockAssignements);
        allConstraints.add(memoryConstraints3D);
        allConstraints.add(deadlineConstraints);
        model.add(allConstraints);

        // Set the optimization limits
        cplex.setParam(IloCplex::Param::TimeLimit, timeout);
        cplex.setParam(IloCplex::Param::MIP::Limits::Nodes, 1000); // Stop after 1000 nodes
        cplex.setParam(IloCplex::Param::Simplex::Limits::Iterations, 5000); // Limit to 5000 iterations
        cplex.setParam(IloCplex::Param::MIP::Tolerances::MIPGap, 0.01); // Stop when gap is <= 1%

        // Solve the model
        cplex.setOut(env.getNullStream());
        // cplex.exportModel("obj.lp");

        if (cplex.solve()) {
            // printValuesA(a, cplex, numCores);
            // printValuesC3D(c_batch, cplex, numCores);

            maxExecutionTime = getMaxExecutionTime3D(cplex, a, c_batch, numCores, params, node_map);
            var.a = convertToBoolMatrix(a, cplex);
            var.u_3D = convertToBoolMatrix3D(u_3D, cplex);
            var.c_3D = convertToBoolMatrix3D(c_batch, cplex);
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

OptimisationResult distributedOptimisationMinExTime_batch(CNN *cnn, PlatformParameters& params, DATA3D *image, const int deadline, const int timeoutSeconds, int granularity) {
    OptimisationResult opt_result;
    opt_result.status = SUCCESS;
    opt_result.layer = cnn->layers;
    opt_result.executionTime = 0;
    DATA3D *input = image;
    DATA3D output;
    std::vector<VariablesHiddenLayers> variablesLayersVec;
    int total_execution = 0;
    while (NULL != opt_result.layer && SUCCESS == opt_result.status && opt_result.layer->type != FC) {
        std::cout << "Processing layer: ";

        if (opt_result.layer->type == 0) {
            std::cout << "Type = Convolution";
        } else if (opt_result.layer->type == 1) {
            std::cout << "Type = Pooling";
        } else {
            std::cout << "Type = Unknown";
        }
                std::cout << ", Name = " << opt_result.layer->name << std::endl;

        // Print the original dimensions of the image
        // std::cout << "Image dimensions before resize: " 
        //         << input->shape.height << " x " 
        //         << input->shape.width << " x " 
        //         << input->shape.depth << std::endl;

        // Resize the input image for the current layer
        DATA3D *resized_input = resizeInputForLayer(input, opt_result.layer);

        // Print the resized image dimensions
        // std::cout << "Image dimensions after resize: " 
        //         << resized_input->shape.height << " x " 
        //         << resized_input->shape.width << " x " 
        //         << resized_input->shape.depth << std::endl;

        // Calculate the new row and column counts for the 'a' matrix
        int newRows = resized_input->shape.height * resized_input->shape.depth; // Total rows = height * depth
        int newCols = resized_input->shape.width; // Columns = width of the resized image

        // Check if there are elements in the 'variablesLayersVec' vector
        if (!variablesLayersVec.empty()) {
            // Access the 'a' matrix from the last layer
            BoolMatrix& a_matrix = variablesLayersVec.back().a;

            // // Print the current dimensions of 'a' before resizing
            // std::cout << "Dimensions of a before resize (rows x columns): "
            //         << a_matrix.size() << " x " 
            //         << (a_matrix.empty() ? 0 : a_matrix[0].size()) << std::endl;

            // Resize the 'a' matrix to match the resized image dimensions
            resizeBoolMatrix(a_matrix, resized_input->shape.width, resized_input->shape.depth);

            // // Print the new dimensions of 'a' after resizing
            // std::cout << "Dimensions of a after resize (rows x columns): "
            //         << a_matrix.size() << " x " 
            //         << (a_matrix.empty() ? 0 : a_matrix[0].size()) << std::endl;
        }
        std::vector<Node> Nodes_list = createNodesRows(resized_input, opt_result.layer, params);
        // if (Nodes_list.empty()) {
        //     std::cout << "The node list is empty." << std::endl;
        // } else {
        //     for (const auto& node : Nodes_list) {
        //         node.display();
        //     }
        // }
        std::tuple<Status, int, int, VariablesHiddenLayers> result;
        int Pixels = resized_input->shape.depth * resized_input->shape.height * resized_input->shape.width;
        int numGroupedPixels = std::ceil(Pixels / (double)granularity);
        std::vector<ImageBatch> batches = generateImageBatches(resized_input->shape.height, resized_input->shape.width, resized_input->shape.depth, opt_result.layer->params.kernels.shape.height, opt_result.layer->params.kernels.stride);
        // for (auto& batch : batches) {
        //     batch.print();
        // }

        /* This if statement identifies all layers from the first layer up to (but not including)
        the second last layer before the FC layer.
        The objective function for these layers is the minimization of execution time. */
        if (opt_result.layer->top->type != FC) {
            /* If the bottom layer is NULL, this indicates the first layer in the network.
            For the first layer, the data is initially in RAM, and we need to copy it to SPRAM*/
            if (opt_result.layer->bottom == NULL) {
                VariablesHiddenLayers emptyVariableLayers;
                result = optimizerMinExTimeRAMtoSPRAM_batch(params, resized_input, Nodes_list, timeoutSeconds, emptyVariableLayers, batches, deadline);
                VariablesHiddenLayers newVars = std::get<3>(result);
                variablesLayersVec.push_back(newVars);
            } else {
                /* For all other layers (after the first), the data transfer is from SPRAM to SPRAM,
                indicating that the data has already been transferred into SPRAM by the previous layer.*/
                result = optimizerMinExTimeSPRAMtoSPRAM_batch(params, resized_input, Nodes_list, timeoutSeconds, variablesLayersVec.back(), batches);
                VariablesHiddenLayers newVars = std::get<3>(result);
                variablesLayersVec.push_back(newVars);
            }
        /* This if statement identifies the last layer before the FC layer.
        This layer execution time has to respect the global deadline of the network. */
        } else {
            result = optimizerDeadline_batch(params, resized_input, Nodes_list, opt_result.executionTime, deadline, timeoutSeconds, variablesLayersVec.back(), batches);
        }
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

        int output_height = ((resized_input->shape.height + 2 * opt_result.layer->params.kernels.padding - opt_result.layer->params.kernels.shape.height) / opt_result.layer->params.kernels.stride) + 1;
        int output_width = ((resized_input->shape.width + 2 * opt_result.layer->params.kernels.padding - opt_result.layer->params.kernels.shape.height) / opt_result.layer->params.kernels.stride) + 1;
        int output_depth = opt_result.layer->data.shape.depth;
        initialize_DATA3D(
            &output,
            output_width,
            output_height,
            output_depth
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