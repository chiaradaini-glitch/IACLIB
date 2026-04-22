#include "../inc/partitioning.hpp"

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

std::pair<int, int> countLayers(CNN* cnn) {
    int totalLayers = 0;
    int fcLayers = 0;
    Layer* layer = cnn->layers;

    while (layer != nullptr) {
        totalLayers++;
        if (layer->type == FC) {
            fcLayers++;
        }
        layer = layer->top;
    }

    return {totalLayers, fcLayers};
}

void printPartitions(const std::vector<Partition>& partitions) {
    std::cout << "=== Partitions ===\n";
    for (const auto& partition : partitions) {
        std::cout << "Partition " << partition.index << ")\n";
        
        for (const auto& layer : partition.layers) {
            std::cout << "  - Layer ID: " << layer.id << " | Type: " << layer.layer->type << "\n";
            
            std::cout << "    Nodes: ";
            for (const auto& [nodeID, nodeInfo] : layer.node_map) {
                std::cout << nodeID << " ";
            }
            std::cout << "\n";
        }
        std::cout << "------------------------\n";
    }
}

std::vector<std::vector<std::map<int, NodeInfo>>> createHorizontalCutsRows(
    LayerData layer_data, 
    const int numHorPartitions
) {
    std::vector<std::vector<std::map<int, NodeInfo>>> nodesPartitions(numHorPartitions);

    int output_height = layer_data.layer->data.shape.height;
    int output_depth  = layer_data.layer->data.shape.depth;

    // std::cout << "Layer shape: height=" << output_height 
    //           << ", depth=" << output_depth << "\n";

    // For each partition, maintain a set of row indices (per-channel)
    std::vector<std::vector<int>> rowIndicesPerPartition(numHorPartitions);

    int baseRows = output_height / numHorPartitions;
    int extra = output_height % numHorPartitions;

    int row = 0;
    for (int i = 0; i < numHorPartitions; ++i) {
        int rowsThisPartition = baseRows + (i < extra ? 1 : 0);
        for (int j = 0; j < rowsThisPartition; ++j) {
            rowIndicesPerPartition[i].push_back(row++);
        }
        // std::cout << "Partition " << i << " assigned rows: ";
        // for (int r : rowIndicesPerPartition[i]) std::cout << r << " ";
        // std::cout << "\n";
    }

    // Assign nodes based on (channel, row) mapping
    for (const auto& [node_id, node_info] : layer_data.node_map) {
        // Decode node index to channel and row
        int channel = node_id / output_height;
        int row = node_id % output_height;

        // std::cout << "Node ID " << node_id << " → channel " << channel << ", row " << row << "\n";

        for (int i = 0; i < numHorPartitions; ++i) {
            if (std::find(rowIndicesPerPartition[i].begin(), rowIndicesPerPartition[i].end(), row) != rowIndicesPerPartition[i].end()) {
                if (nodesPartitions[i].empty())
                    nodesPartitions[i].emplace_back();

                nodesPartitions[i][0][node_id] = node_info;
                // std::cout << "  → Assigned to partition " << i << "\n";
                break;
            }
        }
    }

    return nodesPartitions;
}

std::vector<std::vector<std::map<int, NodeInfo>>> createHorizontalCuts(LayerData layer_data, const int numHorPartitions, const PlatformParameters& params) {
    
    std::vector<std::vector<std::map<int, NodeInfo>>> nodesPartitions(numHorPartitions);
    std::vector<std::pair<int, int>> partitions(numHorPartitions);

    int output_height = layer_data.layer->data.shape.height;
    int output_width = layer_data.layer->data.shape.width;

    int baseSize = output_height / numHorPartitions;  // Minimum size of each partition
    int extra = output_height % numHorPartitions;     // Extra rows to distribute

    int start_row = 0;
    // std::cout << "Splitting layer '" << layer_data.layer->name 
    //           << "' (height: " << output_height 
    //           << ", width: " << output_width 
    //           << ") into " << numHorPartitions << " partitions.\n";

    for (int i = 0; i < numHorPartitions; i++) {
        int partitionSize = baseSize + (i < extra ? 1 : 0);  // Distribute extra rows to first partitions
        int end_row = start_row + partitionSize - 1;
        
        int start_pixel = start_row * output_width;
        int end_pixel = (end_row + 1) * output_width - 1;  // Convert rows to pixel indices

        partitions[i] = {start_pixel, end_pixel};  // Store as pixel index ranges
        // std::cout << "  Partition " << i << ": [" << start_pixel << " - " << end_pixel << "]\n";
        
        start_row += partitionSize;
    }

    // std::cout << "Layer Node Map Content before partitioning:\n";
    // for (const auto& [node_id, node_info] : layer_data.node_map) {
    //     std::cout << "  Node " << node_id << " has " << node_info.pixels.size() << " pixels.\n";
    //     for (const auto& pixel : node_info.pixels) {
    //         std::cout << "    Pixel: " << pixel << "\n";
    //     }
    // }

    // Step 2: Assign nodes to partitions based on their pixel set
    for (const auto& [node_id, node_info] : layer_data.node_map) {  // Iterate over all nodes
        for (int i = 0; i < numHorPartitions; i++) {
            if (node_id >= partitions[i].first && node_id <= partitions[i].second) {
                if (nodesPartitions[i].empty()) {
                    nodesPartitions[i].emplace_back();
                }
                nodesPartitions[i][0][node_id] = node_info;  // Assign node to partition i
                // std::cout << "  Node " << node_id << ") assigned to Partition " << i << "\n";
                // for (const auto& pixel : node_info.pixels) {
                //     std::cout << "    Pixel: " << pixel << "\n";
                // }
                break;  // Stop checking once it's assigned
            }
        }
    }

    return nodesPartitions;
}

// std::vector<Partition> horizontalPartitioning(std::vector<VariablesHiddenLayers>& variablesLayersVec, DATA3D* image, std::vector<Partition> verticalPartitions, const int numHorPartitions, const PlatformParameters& params) {
//     int numCores = params.core_count;
//     std::vector<Partition> horizontalPartitions;
//     int core = 0;
//     int partitionIndex = 0;
//     // First, add the FC layer partition (first partition) as is
//     horizontalPartitions.push_back(verticalPartitions[0]);
//     core++;
//     partitionIndex++;
//     // Process remaining partitions
//     for (int p = 1; p < verticalPartitions.size(); p++) {
//         // std::cout << "Currently processing vertical partition: " << p << std::endl;
//         // std::cout << "\nProcessing vertical partition " << p << std::endl;
//         const auto& partition = verticalPartitions[p];
//         std::vector<std::map<int, NodeInfo>> partitionedNodeMaps(numHorPartitions);
//         // Create new partitions for each horizontal split
//         std::vector<Partition> newPartitions(numHorPartitions);
//         for (int j = 0; j < numHorPartitions; j++) {
//             newPartitions[j].core = core + j;
//             newPartitions[j].index = partitionIndex + j;
//             // std::cout << "Created horizontal partition " << newPartitions[j].index 
//             //           << " with core " << newPartitions[j].core << std::endl;
//         }
//         // Process each layer in the current vertical partition
//         for (int i = 0; i < partition.layers.size(); i++) {
//             std::cout << "Processing layer " << i << " of partition " << partition.index << std::endl;
//             if (i == 0) {
//                 // Initial horizontal split for the first layer
//                 auto horizontalCuts = createHorizontalCuts(partition.layers[i], numHorPartitions, params);
//                 // Distribute the nodes to new partitions
//                 for (int j = 0; j < numHorPartitions; j++) {
//                     LayerData newLayerData = partition.layers[i];
//                     newLayerData.node_map = horizontalCuts[j][0];
//                     newPartitions[j].layers.push_back(newLayerData);
//                     partitionedNodeMaps[j] = horizontalCuts[j][0];
//                     // std::cout << "Added layer " << i << " to partition " << newPartitions[j].index 
//                     //           << " with " << horizontalCuts[j][0].size() << " nodes" << std::endl;
//                 }
//             } else {
//                 // For subsequent layers, distribute nodes based on dependencies
//                 std::cout << "DOES IT EVER GO HERE" << std::endl;
//                 std::vector<std::map<int, NodeInfo>> newNodeMaps(numHorPartitions);
//                 for (const auto& [node_id, node_info] : partition.layers[i].node_map) {
//                     for (int j = 0; j < numHorPartitions; j++) {
//                         for (const auto& [prev_id, prev_info] : partitionedNodeMaps[j]) {
//                             if (prev_info.pixels.count(node_id)) {
//                                 newNodeMaps[j][node_id] = node_info;
//                                 break;
//                             }
//                         }
//                     }
//                 }
//                 // Add the layer to each partition
//                 for (int j = 0; j < numHorPartitions; j++) {
//                     LayerData newLayerData = partition.layers[i];
//                     newLayerData.node_map = newNodeMaps[j];
//                     newPartitions[j].layers.push_back(newLayerData);
//                 }
//                 partitionedNodeMaps = newNodeMaps;
//             }
//         }
//         // Add all new partitions to the result
//         for (const auto& newPartition : newPartitions) {
//             // std::cout << "\nAdding partition " << newPartition.index 
//             //           << " to final result with " << newPartition.layers.size() 
//             //           << " layers" << std::endl;
//             horizontalPartitions.push_back(newPartition);
//         }
//         core += numHorPartitions;
//         partitionIndex += numHorPartitions;
//     }
//     return horizontalPartitions;
// }

std::vector<Partition> horizontalPartitioning(
    std::vector<VariablesHiddenLayers>& variablesLayersVec,
    DATA3D* image,
    std::vector<Partition> verticalPartitions,
    const int numHorPartitions,
    const PlatformParameters& params
) {
    int numCores = params.core_count;
    std::vector<Partition> horizontalPartitions;
    int core = 0;
    int partitionIndex = 0;
    std::vector<std::map<int, NodeInfo>> prevPartitionedNodeMaps;
    for (int i = verticalPartitions.size() - 1; i >= 0; i--) {
        const auto& partition = verticalPartitions[i];
        // for (const auto& [node_id, node_info] : partition.layers[0].node_map) {
        //     std::cout << "  Node " << node_id << " has " << node_info.pixels.size() << " pixels.\n";
        //     for (const auto& pixel : node_info.pixels) {
        //         std::cout << "    Pixel: " << pixel << "\n";
        //     }
        // }
        if (partition.layers[0].layer->type == FC) {
            // Handle FC normally, no split
            Partition newPartition = partition;
            newPartition.index = partitionIndex++;
            horizontalPartitions.push_back(newPartition);
            continue;
        }
        if (partition.layers[0].first_cut) {
            // Last layer before FC: perform first cut
            // std::cout << "Layer Node Map Content before partitioning:\n";
            auto horizontalCuts = createHorizontalCuts(partition.layers[0], numHorPartitions, params);
            for (int j = 0; j < numHorPartitions; j++) {
                Partition newPartition;
                newPartition.index = partitionIndex++;
                LayerData newLayerData = partition.layers[0];
                newLayerData.node_map = horizontalCuts[j][0]; // First layer cut
                newPartition.layers.push_back(newLayerData);
                horizontalPartitions.push_back(newPartition);
                // for (const auto& [node_id, node_info] : horizontalCuts[j][0]) {
                //     std::cout << "Node ID: " << node_id << std::endl;
                //     std::cout << "pixels: ";
                //     for (const auto& pixel : node_info.pixels) {
                //         std::cout << pixel << " ";
                //     }
                //     std::cout << std::endl;
                // }
            }
            // Save partitioned nodes for next dependency propagation
            prevPartitionedNodeMaps.clear();
            for (int j = 0; j < numHorPartitions; j++) {
                prevPartitionedNodeMaps.push_back(horizontalCuts[j][0]);
            }
        } else {
            // Regular dependency-based cut
            std::vector<std::map<int, NodeInfo>> newNodeMaps(numHorPartitions);
            // std::cout << "Processing layer " << i << " of partition " << partition.index << std::endl;
            // std::cout << "layer " << partition.layers[0].layer->name 
            //           << " has " << partition.layers[0].node_map.size() 
            //           << " nodes" << std::endl;
            for (const auto& [node_id, node_info] : partition.layers[0].node_map) {
                // std::cout << "Node ID: " << node_id << std::endl;
                for (int j = 0; j < prevPartitionedNodeMaps.size(); j++) {
                    for (const auto& [prev_id, prev_info] : prevPartitionedNodeMaps[j]) {
                        // std::cout << "Checking against previous partition " << j 
                        //           << " with node ID " << prev_id << std::endl;
                        if (prev_info.pixels.count(node_id)) {
                            // std::cout << "Node of prev layer " << prev_id 
                            //           << " has dependency on node " << node_id 
                            //           << " in layer " << partition.layers[0].layer->name 
                            //           << std::endl;
                            newNodeMaps[j][node_id] = node_info;
                            break;
                        }
                    }
                }
            }
            for (int j = 0; j < numHorPartitions; j++) {
                Partition newPartition;
                newPartition.index = partitionIndex++;
                LayerData newLayerData = partition.layers[0];
                newLayerData.node_map = newNodeMaps[j];
                newPartition.layers.push_back(newLayerData);
                horizontalPartitions.push_back(newPartition);
            }
            // Update for next iteration
            prevPartitionedNodeMaps = newNodeMaps;
        }
    }
    return horizontalPartitions;
}

std::vector<Partition> horizontalPartitioningRows(
    std::vector<VariablesHiddenLayers>& variablesLayersVec,
    DATA3D* image,
    std::vector<Partition> verticalPartitions,
    const int numHorPartitions,
    const PlatformParameters& params
) {
    int numCores = params.core_count;
    std::vector<Partition> horizontalPartitions;
    int core = 0;
    int partitionIndex = 0;

    std::vector<std::map<int, NodeInfo>> prevPartitionedNodeMaps;

    for (int i = verticalPartitions.size() - 1; i >= 0; i--) {
        const auto& partition = verticalPartitions[i];
        const auto& layer = partition.layers[0].layer;
        int output_width = layer->data.shape.width;

        if (layer->type == FC) {
            Partition newPartition = partition;
            newPartition.index = partitionIndex++;
            horizontalPartitions.push_back(newPartition);
            continue;
        }

        if (partition.layers[0].first_cut) {
            auto horizontalCuts = createHorizontalCutsRows(partition.layers[0], numHorPartitions);
            std::cout << "Processing layer " << i
                        << " name: " << partition.layers[0].layer->name
                        << " with " << partition.layers[0].node_map.size()
                        << " nodes and " << horizontalCuts.size()
                        << " horizontal cuts." << std::endl;
            for (int j = 0; j < numHorPartitions; j++) {
                if (horizontalCuts.size() <= j || horizontalCuts[j].size() == 0) {
                    throw std::runtime_error("[Error] horizontalCuts[" + std::to_string(j) + "] is missing or empty!");
                }

                Partition newPartition;
                newPartition.index = partitionIndex++;

                LayerData newLayerData = partition.layers[0]; // assuming safe copy
                newLayerData.node_map = horizontalCuts[j][0]; // check that this is valid

                newPartition.layers.push_back(newLayerData);
                horizontalPartitions.push_back(newPartition);
            }
            prevPartitionedNodeMaps.clear();
            for (int j = 0; j < numHorPartitions; j++) {
                prevPartitionedNodeMaps.push_back(horizontalCuts[j][0]);
            }

        } else {
            std::vector<std::map<int, NodeInfo>> newNodeMaps(numHorPartitions);

            for (const auto& [node_id, node_info] : partition.layers[0].node_map) {
                int row_start_pixel = node_id * output_width;
                int row_end_pixel = row_start_pixel + output_width - 1;

                for (int j = 0; j < prevPartitionedNodeMaps.size(); j++) {
                    for (const auto& [prev_id, prev_info] : prevPartitionedNodeMaps[j]) {
                        for (int pixel : prev_info.pixels) {
                            if (pixel >= row_start_pixel && pixel <= row_end_pixel) {
                                newNodeMaps[j][node_id] = node_info;
                                goto assigned; // break outer loops
                            }
                        }
                        if (prev_info.pixels.empty()) {
                            std::cout << "Warning: prev_info.pixels is empty for node " << prev_id << std::endl;
                        }
                    }
                }
            assigned:;
            }

            for (int j = 0; j < numHorPartitions; j++) {
                Partition newPartition;
                newPartition.index = partitionIndex++;

                LayerData newLayerData = partition.layers[0];
                newLayerData.node_map = newNodeMaps[j];

                newPartition.layers.push_back(newLayerData);
                horizontalPartitions.push_back(newPartition);

            }

            prevPartitionedNodeMaps = newNodeMaps;
        }
    }

    return horizontalPartitions;
}

std::vector<Partition> horizontalPartitioningRows_separatingLayers(
    std::vector<VariablesHiddenLayers>& variablesLayersVec,
    DATA3D* image,
    std::vector<Partition> verticalPartitions,
    const int numHorPartitions,
    const PlatformParameters& params
) {
    int numCores = params.core_count;
    std::vector<Partition> horizontalPartitions;
    int core = 0;
    int partitionIndex = 0;

    for (int i = verticalPartitions.size() - 1; i >= 0; i--) {
        const auto& partition = verticalPartitions[i];
        const auto& layer = partition.layers[0].layer;
        int output_width = layer->data.shape.width;
        int output_height = layer->data.shape.height;

        if (layer->type == FC) {
            Partition newPartition = partition;
            newPartition.index = partitionIndex++;
            horizontalPartitions.push_back(newPartition);
            continue;
        }

                        //     std::cout << "Processing layer " << i
                        // << " name: " << partition.layers[0].layer->name
                        // << " with " << partition.layers[0].node_map.size()
                        // << " nodes and " << numHorPartitions
                        // << " horizontal cuts." << std::endl;

        // Skip cutting if the height is too small to divide meaningfully
        if (output_height < numHorPartitions) {
            Partition newPartition = partition;
            newPartition.index = partitionIndex++;
            horizontalPartitions.push_back(newPartition);
            continue;
        }
        auto horizontalCuts = createHorizontalCutsRows(partition.layers[0], numHorPartitions);
        for (int j = 0; j < numHorPartitions; j++) {
            if (horizontalCuts.size() <= j || horizontalCuts[j].size() == 0) {
                throw std::runtime_error("[Error] horizontalCuts[" + std::to_string(j) + "] is missing or empty!");
            }

            Partition newPartition;
            newPartition.index = partitionIndex++;

            LayerData newLayerData = partition.layers[0];
            newLayerData.node_map = horizontalCuts[j][0];

            newPartition.layers.push_back(newLayerData);
            horizontalPartitions.push_back(newPartition);
        }
    }

    return horizontalPartitions;
}

void resetLayerMatrices(VariablesHiddenLayers& layerVars, int numCores) {
    // Reset `a` matrix
    for (int core = 0; core < numCores; ++core) {
        for (int node = 0; node < layerVars.a[core].size(); ++node) {
            layerVars.a[core][node] = false;
        }
    }

    if (layerVars.is3D) {
        // Reset `u_3D` and `c_3D` matrices
        for (int core = 0; core < numCores; ++core) {
            for (int depth = 0; depth < layerVars.u_3D[core].size(); ++depth) {
                for (int pixel = 0; pixel < layerVars.u_3D[core][depth].size(); ++pixel) {
                    layerVars.u_3D[core][depth][pixel] = false;
                }
            }
            for (int depth = 0; depth < layerVars.c_3D[core].size(); ++depth) {
                for (int pixel = 0; pixel < layerVars.c_3D[core][depth].size(); ++pixel) {
                    layerVars.c_3D[core][depth][pixel] = false;
                }
            }
        }
    } else {
        // Reset `u` and `c` matrices for non-3D cases
        for (int core = 0; core < numCores; ++core) {
            for (int pixel = 0; pixel < layerVars.u[core].size(); ++pixel) {
                layerVars.u[core][pixel] = false;
            }
            for (int pixel = 0; pixel < layerVars.c[core].size(); ++pixel) {
                layerVars.c[core][pixel] = false;
            }
        }
    }
}

// std::vector<Partition> verticalPartitioning(std::vector<VariablesHiddenLayers>& variablesLayersVec, int numVerPartitions, int numCores, const PlatformParameters& params) {
//     std::vector<Partition> partitions(numVerPartitions); // Initialize partitions upfront
//     int firstFCLayerIndex = -1;
//     // Find the index of the first fully connected (FC) layer
//     for (int i = 0; i < variablesLayersVec.size(); i++) {
//         if (variablesLayersVec[i].layer->type == FC) {
//             firstFCLayerIndex = i;
//             break;
//         }
//     }
//     if (firstFCLayerIndex == -1) {
//         std::cerr << "No fully connected (FC) layers found!" << std::endl;
//         return partitions;
//     }
//     int partitionIndex = 0;  // Start from the first partition (0-based index)
//     int core = 0;            // Start from the first core
//     Partition currentPartition;
//     // Iterate through the layers in reverse (starting from the last layer)
//     for (int i = variablesLayersVec.size() - 1; i >= 0; i--) {
//         VariablesHiddenLayers& layerVars = variablesLayersVec[i];
//         LayerData layerData;
//         layerData.id = i;
//         layerData.layer = layerVars.layer;
//         layerData.node_map = layerVars.node_map;
//         // If the layer is part of the FC layers (>= firstFCLayerIndex)
//         if (i >= firstFCLayerIndex) {
//             // Assign the layer to the current partition
//             currentPartition.index = partitionIndex;
//             currentPartition.core = core;
//             currentPartition.layers.push_back(layerData);
//             // Ensure the partition has layers, otherwise push it to partitions
//             if (partitions[partitionIndex].layers.empty()) {
//                 partitions[partitionIndex] = currentPartition; // Create new partition with the current layer
//             } else {
//                 partitions[partitionIndex].layers.push_back(layerData); // Just update the existing partition
//             }
//             // Debug output
//             // std::cout << "[DEBUG] Layer " << i << " assigned to Partition " << partitionIndex
//             //           << " (Core " << core << ")\n";
//         } else {
//             // For layers before the FC layer, assign them based on the remaining partitions
//             if (partitionIndex < numVerPartitions - 1) {
//                 partitionIndex++; // Move to the next partition
//                 core = partitionIndex % numCores; // Round-robin core assignment
//                 Partition currentPartition;
//                 // Create a new partition for this layer
//                 currentPartition.index = partitionIndex;
//                 currentPartition.core = core;
//                 currentPartition.layers.push_back(layerData);
//                 partitions[partitionIndex] = currentPartition;
//                 // Debug output
//                 // std::cout << "[DEBUG] Layer " << i << " assigned to Partition " << partitionIndex
//                 //           << " (Core " << core << ")\n";
//             } else {
//                 // If there are no more vertical partitions, add layers to the last partition
//                 partitions[partitionIndex].layers.push_back(layerData);
//                 // Debug output
//                 // std::cout << "[DEBUG] Layer " << i << " assigned to Partition " << partitionIndex
//                 //           << " (Core " << core << ")\n";
//             }
//         }
//     }
//     // Return the partitions with the layers assigned
//     return partitions;
// }

std::vector<Partition> verticalPartitioning(
    std::vector<VariablesHiddenLayers>& variablesLayersVec, 
    int numVerPartitions, 
    int numCores, 
    const PlatformParameters& params
) {
    std::vector<Partition> partitions; // This will hold the partitions we create
    int core = 0;  // Start with the first core
    int partitionIndex = 0;  // Partition index starts from 0

    // Step 1: Find the index of the first FC layer
    int first_fc_index = -1;
    for (int i = 0; i < variablesLayersVec.size(); i++) {
        if (variablesLayersVec[i].layer->type == FC) {
            first_fc_index = i;
            break;
        }
    }

    if (first_fc_index == -1) {
        std::cerr << "[ERROR] No Fully Connected (FC) layer found!" << std::endl;
    }

    int last_before_fc_index = first_fc_index - 1;  // The last layer before FC

    // Step 2: Iterate through all layers independently
    for (int i = 0; i < variablesLayersVec.size(); i++) {

        VariablesHiddenLayers& layerVars = variablesLayersVec[i];
        LayerData layerData;
        layerData.id = i;
        layerData.layer = layerVars.layer;
        layerData.node_map = layerVars.node_map;
        // std::cout << "vertical" << std::endl;

        // If this is the last layer before FC, set first_cut = true
        if (i == last_before_fc_index) {
            layerData.first_cut = true;
            // std::cout << "[DEBUG] Layer " << i << " is the last before FC. Marking first_cut = true.\n";
        }

        // Create a new partition for this layer
        Partition currentPartition;
        currentPartition.index = partitionIndex;
        currentPartition.layers.push_back(layerData);  // Add the current layer to this partition
        
        // Add the current partition to the partitions list
        partitions.push_back(currentPartition);

        // Debug output
        // std::cout << "[DEBUG] Layer " << i << " assigned to Partition " << partitionIndex << "\n";

        // Update partition index and core for the next layer
        partitionIndex++;  // Move to the next partition
        core = partitionIndex % numCores;  // Round-robin core assignment
    }

    // Return the partitions with the layers independently assigned
    return partitions;
}

std::vector<Partition> firstPartitioning(CNN *cnn, DATA3D* image, PlatformParameters& params) {
    std::vector<Partition> bigPartition(1);
    bigPartition[0].index = 0;

    Layer *iterator = cnn->layers;
    DATA3D *input = image;
    DATA3D *output = nullptr;
    int layerCount = 0;

    while (iterator != nullptr) {
        std::vector<Node> nodes_list = createNodesRows(input, iterator, params);

        int pixels = input->shape.depth * input->shape.height * input->shape.width;
        nodeDataMap node_map = node_translation(nodes_list, pixels);

        LayerData newLayer;
        newLayer.id = iterator->type;
        newLayer.layer = iterator;
        newLayer.node_map = node_map;
        bigPartition[0].layers.push_back(newLayer);

        // // Allocate new output
        output = new DATA3D;
        initialize_DATA3D(output, iterator->data.shape.width, iterator->data.shape.height, iterator->data.shape.depth);

        // Clean previous input if it's not the initial image
        if (input != image) {
            free_DATA3D(input);
            delete input;
        }
        input = output;
        iterator = iterator->top;
        
    }

    if (input != image) {
        free_DATA3D(input);
        delete input;
    }

    return {bigPartition};
}

std::vector<Partition> generalPartitioning(CNN *cnn, DATA3D* image, PlatformParameters& params, int numVerPartitions, int numHorPartitions) {

    std::vector<Partition> partitions;
    Layer *iterator = cnn->layers;
    DATA3D *input = image;
    DATA3D output;
    int numCores = params.core_count;
    std::vector<VariablesHiddenLayers> variablesLayersVec;

    variablesLayersVec = initializeLayerVariables(cnn, input, params, numCores);
    std::vector<Partition> verticalPartitions = verticalPartitioning(variablesLayersVec, numVerPartitions, numCores, params);
    std::vector<Partition> horizontalPartitions = horizontalPartitioningRows_separatingLayers(variablesLayersVec, image, verticalPartitions, numHorPartitions, params);

    return {horizontalPartitions};
}
