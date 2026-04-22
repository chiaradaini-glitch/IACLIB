#ifndef NODE_HPP
#define NODE_HPP

#include <vector>
#include <map>
#include <string>

#include "data.h"
#include "../inc/platform.hpp"

enum Operation
{
    MULTIPLICATION = 0,
    ADDITION = 1,
    COMPARAISON = 2,
};

enum MemCopyDirection
{
    MM_TO_SM = 0,
    SM_TO_MM = 1,
    SM_TO_SM = 2,
};

std::string direction_to_string(enum MemCopyDirection direction_);
std::string operation_to_string(enum Operation op);

class MemCopy
{
private:
    int id;
    int s_index, f_index;
    enum MemCopyDirection direction;

public:
    MemCopy();
    ~MemCopy();
    MemCopy(int id, int s_index_, int f_index_, enum MemCopyDirection direction_);
    std::string to_string() const;
    // int calculateSIndex(int output_idx, DATA3D* input, int stride, DATA3D* output, int memcopy) const;
    // int calculateFIndex(int output_idx, DATA3D* input, int stride, DATA3D* kernel, DATA3D* output, int memcopy) const;
    int getSIndex();
    int getFIndex();
    void setSIndex(int s_index_value);
    void setFIndex(int f_index_value);
    MemCopy merge(MemCopy other);
    friend bool isInterleaving(const MemCopy cp1, const MemCopy cp2);

};

class Node
{
private:
    int id;
    std::map<enum ::Operation, int> operations;
    std::vector<MemCopy> mem_copies;

public:
    Node(int id_);
    Node();
    ~Node();
    int computation_cost = 0;
    int memory_size = 0;
    int memory_cost = 0;
    std::vector<int> pixels;
    std::vector<Node> children;
    int calculateTotalCost();
    int getID() const;
    // int calculateMemorySize(PlatformParameters& params);
    // int calculateComputationTime(PlatformParameters& params);
    // int calculateMemoryCost(PlatformParameters& params, int totalMemorySize);
    // void updateMetrics(PlatformParameters& params);
    int getMemCopyCount();
    void setOperationCount(enum Operation op, int count);
    int getOperationCount(enum Operation op) const;
    void addMemCpy(MemCopy &cpy);
    void display() const;
    void printChildren();
    void addChild(Node &child);
    void mergeChildren();
    Node mergeTwoNodes(Node n1, Node n2);
    // std::vector<int> calculateConvInputIdx();
    int getComputationTime() const;
    int getMemorySize() const;
    int getMemoryCost() const;
    std::vector<MemCopy>& getMemCopies();
    std::vector<MemCopy>::iterator mem_begin();
    std::vector<MemCopy>::iterator mem_end();
    friend class NodeCreationTest;
    std::vector<int> operation_indices;

};

#endif