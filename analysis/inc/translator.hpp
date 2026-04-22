#ifndef TRANSLATOR_HPP
#define TRANSLATOR_HPP

#include <iostream>
#include <vector>
#include <map>
#include <unordered_set>

#include "../inc/node.hpp"
#include "../inc/node_creation.hpp"

struct NodeInfo {
    int id;
    int memorySize;
    int memoryCost;
    int computationTime;
    int multiplicationCount;
    int comparisonCount;

    std::unordered_set<int> pixels;
    std::vector<int> operation_indices;

    void print() const {
        std::cout << "Node ID: " << id 
                  << ", Memory Size: " << memorySize 
                  << ", Memory Cost: " << memoryCost 
                  << ", Computation Time: " << computationTime 
                  << ", Pixels: ";
        for (int pixel : pixels) {
            std::cout << pixel << " ";
        }
        std::cout << std::endl;
    }
};

typedef std::map<int, NodeInfo> nodeDataMap;

nodeDataMap node_translation(const std::vector<Node>& node_list, int pixels);

#endif