#include "../inc/heuristic_functions.hpp"

int findFirstFCLayer(CNN* cnn) {
    int index = 0;
    Layer* layer = cnn->layers;

    while (layer != NULL) {
        if (layer->type == FC) {
            return index;
        }
        layer = layer->top;
        index++;
    }

    return std::numeric_limits<int>::max();
}

std::pair<std::vector<std::vector<Node>>, std::unordered_map<int, int>> partitioning(DATA3D* image, const int numPartitions, const PlatformParameters& params) {
    int pixels = image->shape.depth * image->shape.height * image->shape.width;
    
    // Ensure valid number of partitions
    if (numPartitions <= 0) {
        throw std::invalid_argument("numPartitions must be greater than 0.");
    }

    int partitionSize = pixels / numPartitions;
    int numCores = params.core_count;

    // Step 1: Initialize partitions and core mapping
    std::vector<std::vector<Node>> partitions(numPartitions);
    std::unordered_map<int, int> nodeToCoreMap;  // Maps node index to assigned core

    // Step 2: Flatten the image into a list of nodes
    std::vector<Node> allNodes;
    allNodes.reserve(pixels);

    for (int d = 0; d < image->shape.depth; ++d) {
        for (int h = 0; h < image->shape.height; ++h) {
            for (int w = 0; w < image->shape.width; ++w) {
                // Create a new node for each pixel
                Node node;
                int nodeIndex = d * (image->shape.height * image->shape.width) + h * image->shape.width + w;
                node.pixels.push_back(nodeIndex);
                allNodes.push_back(node);
            }
        }
    }

    // Step 3: Distribute nodes evenly across partitions and assign cores
    for (size_t i = 0; i < allNodes.size(); ++i) {
        int partitionIndex = i / partitionSize;  // Determine partition
        if (partitionIndex >= numPartitions) {
            partitionIndex = numPartitions - 1;  // Ensure all nodes are assigned
        }

        // Assign core in a round-robin fashion
        int assignedCore = partitionIndex % numCores;

        // Add node to partition
        partitions[partitionIndex].push_back(allNodes[i]);

        // Store mapping of node to assigned core
        nodeToCoreMap[allNodes[i].pixels[0]] = assignedCore;
    }

    return {partitions, nodeToCoreMap};
}

void partitionLayers(std::vector<VariablesHiddenLayers>& variablesLayersVec, 
                     int numVerPartitions, int numHorPartitions, int numCores,
                     DATA3D* image, const PlatformParameters& params) {

    int firstFCLayerIndex = -1;

    for (int i = 0; i < variablesLayersVec.size(); i++) {
        if (variablesLayersVec[i].layer->type == FC && firstFCLayerIndex == -1) {
            firstFCLayerIndex = i;
        }
    }

    for (int i = 0; i < variablesLayersVec.size(); i++) {
        VariablesHiddenLayers& layerVars = variablesLayersVec[i];

        // ✅ Ensure numVerPartitions starts correctly at 0
        int currentPartition = (i < firstFCLayerIndex) ? numVerPartitions : numVerPartitions + 1;

        std::cout << "🔹 Layer " << i << " (Type: " << layerVars.layer->type 
                  << ") is in Vertical Partition " << currentPartition << std::endl;

        if (layerVars.layer->type == CONVOLUTION || layerVars.layer->type == POOLING) {
            
            // ✅ Ensure numHorPartitions is always at least 1
            int safeNumHorPartitions = (numHorPartitions > 0) ? numHorPartitions : 1;
            auto [partitions, nodeToCoreMap] = partitioning(image, safeNumHorPartitions, params);

            for (int partitionIndex = 0; partitionIndex < partitions.size(); partitionIndex++) {
                for (const Node& node : partitions[partitionIndex]) {
                    int coreIndex = nodeToCoreMap.at(node.pixels[0]);

                    for (int pixel : node.pixels) {
                        layerVars.a[coreIndex][pixel] = true;
                    }
                }
            }
        }
    }
}

