#include "../inc/heuristic.hpp"

std::vector<Partition> heuristicPartitioning(CNN *cnn, PlatformParameters& params, DATA3D *image, int numVerPartitions, int numHorPartitions){
    DATA3D *input = image;
    DATA3D output;
    int numCores = params.core_count;
    std::vector<Partition> partitions;

    if ( numVerPartitions == 1 && numHorPartitions == 1){
        partitions = firstPartitioning(cnn, image, params);
        // for (const auto& partition : partitions) {
        //     std::cout << "Partition Index: " << partition.index << std::endl;

        //     for (const auto& layer : partition.layers) {
        //         std::cout << "  Layer ID: " << layer.id << std::endl;
        //         std::cout << "    Layer Name: " << layer.layer->name << std::endl;

        //         if (layer.node_map.empty()) {
        //             std::cout << "    No nodes in this layer." << std::endl;
        //         }
        //         for (const auto& [node_id, node_info] : layer.node_map) {
        //             std::cout << "    Node ID: " << node_id << std::endl;
        //             std::cout << "      Pixels: ";
        //             for (int pixel : node_info.pixels) {
        //                 std::cout << pixel << " ";
        //             }
        //             std::cout << std::endl;
        //             std::cout << "      Operation Indices: ";
        //             for (int op_index : node_info.operation_indices) {
        //                 std::cout << op_index << " ";
        //             }   
        //             std::cout << std::endl;
        //             std::cout << "      Operation Count: " << node_info.operation_indices.size() << std::endl;
        //         }
        //     }
        //     std::cout << "------------------------" << std::endl;
        // }
        return partitions;
    } else {
        partitions = generalPartitioning(cnn, image, params, numVerPartitions, numHorPartitions);
        // for (const auto& partition : partitions) {
        //     std::cout << "Partition Index: " << partition.index << std::endl;

        //     for (const auto& layer : partition.layers) {
        //         std::cout << "  Layer ID: " << layer.id << std::endl;
        //         std::cout << "    Layer Type: " << layer.layer->type << std::endl;
        //         std::cout << "    Layer Name: " << layer.layer->name << std::endl;
        //         if (layer.node_map.empty()) {
        //             std::cout << "    No nodes in this layer." << std::endl;
        //         }
        //         std::cout << "    it contains " << layer.node_map.size() << " nodes." << std::endl;
        //         for (const auto& [node_id, node_info] : layer.node_map) {
        //             std::cout << "    Node ID: " << node_id << std::endl;
        //             std::cout << "      Pixels: ";
        //             for (int pixel : node_info.pixels) {
        //                 std::cout << pixel << " ";
        //             }
        //             std::cout << std::endl;
        //             std::cout << "      Operation Indices: ";
        //             for (int op_index : node_info.operation_indices) {
        //                 std::cout << op_index << " ";
        //             }
        //             std::cout << std::endl;
        //         }
        //     }
        //     std::cout << "------------------------" << std::endl;
        // }
        return partitions;
    }

}

