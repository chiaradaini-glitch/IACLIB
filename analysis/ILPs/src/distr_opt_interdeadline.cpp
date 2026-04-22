#include "../inc/distr_opt_interdeadline.hpp"
#include "../inc/distr_opt_minex.hpp"
#include "../inc/print.hpp"

//  * This function calculates the average pixel count across all layers in the CNN,
//  * excluding the fully connected (FC) layer. It iterates through each layer,
//  * sums their pixel counts, and then returns the average as an integer.
int calculateAveragePixelCount(CNN *cnn) {
    int totalPixelCount = 0;
    int numLayers = 0;
    Layer *iterator = cnn->layers;
    
    while (iterator != NULL && iterator->type != FC) {
        int pixelCount = iterator->data.shape.width * iterator->data.shape.height * iterator->data.shape.depth;
        totalPixelCount += pixelCount;
        numLayers++;
        iterator = iterator->top;
    }

    return (numLayers > 0) ? totalPixelCount / numLayers : 0;
}

//  * This function returns the count of remaining layers from the current layer
//  * up to (but not including) the fully connected (FC) layer.
int getRemainingLayerCount(Layer* currentLayer) {
    int numLayers = 0;
    while (currentLayer != NULL && currentLayer->type != FC) {
        numLayers++;
        currentLayer = currentLayer->top;
    }
    return numLayers;
}

//  * This function calculates the intermediate deadline for the current layer
//  * based on the remaining deadline, the remaining number of layers, and the 
//  * size of the input data. The base pixel count is used to normalize the 
//  * pixel count of the input data.
int createIntermediateDeadline(int remainingDeadline, int remainingLayers, DATA3D* input, int basePixelCount, float layer_weight, int layer_count) {

    int pixelCount = input->shape.width * input->shape.height * input->shape.depth;
        // std::cout << "IpixelCount: " << pixelCount << std::endl;
    double imageSizeFactor = static_cast<double>(pixelCount) / basePixelCount;
        // std::cout << "imageSizeFactor: " << imageSizeFactor << std::endl;

    int adjustedDeadline = static_cast<int>(remainingDeadline / remainingLayers);
        //     std::cout << "remainingDeadline: " << remainingDeadline << std::endl;

        // std::cout << "adjustedDeadline: " << adjustedDeadline << std::endl;

        if (layer_weight * imageSizeFactor <= 0.7) {
            // Adjust to ensure product of layer_weight and imageSizeFactor is greater than 0.7
            layer_weight = 0.7 / imageSizeFactor;
        }
    int intermediateDeadline = static_cast<int>(adjustedDeadline * imageSizeFactor * layer_weight);
    // std::cout << "imageSizeFactor: " << imageSizeFactor << std::endl;
    // std::cout << "layer_weight: " << layer_weight << std::endl;

    //     std::cout << "intermediateDeadline: " << intermediateDeadline << std::endl;

    // std::cout << std::endl;
    return intermediateDeadline;
}

// Function to calculate weighted deadlines for layers
std::vector<float> calculateWeights(int numLayers) {
    std::vector<float> weights(numLayers);

    for (int i = 0; i < numLayers; ++i) {
        if (i == 0) {
            weights[i] = 3.8;
        } else {
            weights[i] = 0.5;
        }
    }

    return weights;
}

std::tuple<Status, int, int> optimizerInterDeadline(PlatformParameters& params, DATA3D *input, const std::vector<Node>& node_list, int intermediate_deadline, int timeout, int granularity) {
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

        IloConstraintArray allConstraints(env);

        // Create constraints
        IloConstraintArray nodeAssignments = createNodeAssignmentConstraints(env, a, numCores, granularity);
        IloConstraintArray pixelAssignements = createPixelAssignmentConstraints(env, a, u, node_map, numCores, pixels);
        IloConstraintArray coalescedBlockAssignements = createCoalescedBlockConstraints(env, a, u, c, node_map, params, numCores, pixels);
        IloConstraintArray deadlineConstraints = createTimeConstraints(env, a, c, params, node_map, numCores, intermediate_deadline);
        IloConstraintArray memoryConstraints = createMemoryConstraints(env, a, c, params, numCores);

        // Create objective function (minimization communications)
        createObjectiveFunctionCommunications(env, a, u, c, params, node_map, numCores);
        
        // Add constraints to the model
        allConstraints.add(nodeAssignments);
        allConstraints.add(pixelAssignements);
        allConstraints.add(coalescedBlockAssignements);
        allConstraints.add(memoryConstraints);
        allConstraints.add(deadlineConstraints);
        model.add(allConstraints);

        // Set the time limit
        cplex.setParam(IloCplex::Param::TimeLimit, timeout);

        // Solve the model
        cplex.setOut(env.getNullStream());
        // cplex.exportModel("obj.lp");

        if (cplex.solve()) {
            maxExecutionTime = getMaxExecutionTime(cplex, a, c, numCores, params, node_map);
            mem_copy = countOnesInC(c, cplex, numCores);
            // printValuesC(c, cplex, numCores);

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

    return std::make_tuple(status, maxExecutionTime, mem_copy);
}

OptimisationResult distributedOptimisationInterDeadline(CNN *cnn, PlatformParameters& params, DATA3D *image, const int global_deadline, const int timeoutSeconds, int granularity) {
    OptimisationResult opt_result;
    opt_result.status = SUCCESS;
    opt_result.layer = cnn->layers;
    opt_result.executionTime = 0;
    DATA3D *input = image;
    DATA3D output;
    
    int basePixels = calculateAveragePixelCount(cnn);
    int previousDeadlines = 0;

    // Count the number of layers
    int numLayers = 0;
    Layer *layerPtr = cnn->layers;
    while (layerPtr != NULL && layerPtr->type != FC) {
        numLayers++;
        layerPtr = layerPtr->top;
    }
    std::vector<float> weights = calculateWeights(numLayers);
    int LayerIdx = 0;

    while (NULL != opt_result.layer && SUCCESS == opt_result.status && opt_result.layer->type != FC) {
        std::vector<Node> Nodes_list = createNodes(input, opt_result.layer, params);
        std::tuple<Status, int, int> result;

        // Get the count of remaining layers from the current layer up to (but not including) the fully connected (FC) layer
        int remainingLayers = getRemainingLayerCount(opt_result.layer);
        // std::cout << "Remaining Layers: " << remainingLayers << std::endl;

        // Calculate the remaining time from the global deadline by subtracting the time already used by previous layers
        int remainingTime = global_deadline - previousDeadlines;
        // std::cout << "Remaining Time: " << remainingTime << std::endl;

        // Calculate the intermediate deadline for the current layer based on the remaining time, 
        // remaining layers, and the pixel count of the input data normalized by the base pixel count
        int intermediateDeadline = createIntermediateDeadline(remainingTime, remainingLayers, input, basePixels, weights[LayerIdx], LayerIdx);
        // std::cout << "Intermediate Deadline (before check): " << intermediateDeadline << std::endl;

        // Ensure the intermediate deadline does not exceed the remaining time of the global deadline
        if ( (previousDeadlines + intermediateDeadline) > global_deadline) {
            intermediateDeadline = global_deadline - remainingTime;
        }
        // std::cout << "Intermediate Deadline (after check): " << intermediateDeadline << std::endl;

        /* This if statement identifies all layers from the first layer up to (but not including)
        the second last layer before the FC layer.
        These layers execution times have to respect the intermediate deadlines of the network. */
        if (opt_result.layer->top->type != FC) {
            result = optimizerInterDeadline(params, input, Nodes_list, intermediateDeadline, timeoutSeconds, granularity);
        /* This if statement identifies the last layer before the FC layer.
        This layer execution time has to respect the global deadline of the network. */
        } else {
            // result = optimizerDeadline(params, input, Nodes_list, opt_result.executionTime, global_deadline, timeoutSeconds, granularity);
        }
        opt_result.executionTime += std::get<1>(result);
        opt_result.status = std::get<0>(result);
        opt_result.c += std::get<2>(result);

        initialize_DATA3D(
            &output,
            opt_result.layer->data.shape.width,
            opt_result.layer->data.shape.height,
            opt_result.layer->data.shape.depth
        );

        previousDeadlines += intermediateDeadline;
        input = &output;
        opt_result.layer = opt_result.layer->top;
        LayerIdx++;
    }

    return opt_result;
}