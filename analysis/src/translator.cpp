#include <iostream>
#include <vector>
#include <map>
#include <unordered_set>

#include "../inc/node.hpp"
#include "../inc/node_creation.hpp"
#include "../inc/translator.hpp"

nodeDataMap node_translation(const std::vector<Node>& node_list, int pixels) {
    std::map<int, NodeInfo> nodeInfoMap;
    for (const auto& node : node_list) {
        int nodeID = node.getID();
        int memorySize = node.getMemorySize();
        int memoryCost = node.getMemoryCost();
        int computationTime = node.getComputationTime();
        int multiplicationCount = node.getOperationCount(MULTIPLICATION);
        int comparisonCount = node.getOperationCount(COMPARAISON);

        NodeInfo nodeInfo;
        nodeInfo.id = nodeID;
        nodeInfo.memorySize = memorySize;
        nodeInfo.memoryCost = memoryCost;
        nodeInfo.computationTime = computationTime;
        nodeInfo.operation_indices = node.operation_indices;
        nodeInfo.multiplicationCount = multiplicationCount;
        nodeInfo.comparisonCount = comparisonCount;

        // Use unordered_set to store the pixels covered by this node
        std::unordered_set<int> pixelsSet;

        // Set pixels to 1 based on the node's pixel list
        for (auto pixel : node.pixels) {
            if (pixel < pixels) {
                pixelsSet.insert(pixel);
            }
        }

        // Assign the pixels set to nodeInfo
        nodeInfo.pixels = pixelsSet;

        nodeInfoMap[nodeID] = nodeInfo;
    }

    return nodeInfoMap;
}