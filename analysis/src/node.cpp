#include "../inc/node.hpp"
#include "../inc/platform.hpp"
#include "data.h"
#include "tools.h"
#include <algorithm>
#include <iostream>
#include <vector>

MemCopy::MemCopy()
{
}
MemCopy::~MemCopy()
{
}

MemCopy::MemCopy(int id, int s_index_, int f_index_, enum MemCopyDirection direction_)
    : s_index(s_index_), f_index(f_index_), direction(direction_)
{
}

MemCopy MemCopy::merge(MemCopy other)
{
        int ss_index = std::min(s_index, other.s_index);
        int ff_index = std::max(f_index, other.f_index);        
        return MemCopy(id, ss_index, ff_index, direction);
}

int MemCopy::getSIndex() 
{
        return s_index;
}               

int MemCopy::getFIndex()
 {
        return f_index;
}

// int MemCopy::calculateSIndex(int output_idx, DATA3D* input, int stride, DATA3D* output, int memcopy) const
// {
//         int h = output_idx / output->shape.width;
//         int w = output_idx % (output->shape.width);
//         int s_index = (h * stride) + (memcopy * input->shape.width * stride) + (w * input->shape.width);
//         return s_index;
// }

// int MemCopy::calculateFIndex(int output_idx, DATA3D* input, int stride, DATA3D* kernel, DATA3D* output, int memcopy) const
// {
//     int h = output_idx / output->shape.width;
//     int w = output_idx % (output->shape.width);
//     int j = kernel->shape.width;
//     int f_index = (h * stride) + (memcopy * input->shape.width * stride) + (w * input->shape.width) + (j - 1);
//     return f_index;
// }

void MemCopy::setSIndex(int s_index_value) {
        s_index = s_index_value;
}

void MemCopy::setFIndex(int f_index_value) {
        f_index = f_index_value;
}

std::string direction_to_string(enum MemCopyDirection direction)
{
        switch (direction)
        {
        case MM_TO_SM:
                return "MM->SM";
        case SM_TO_MM:
                return "SM->MM";
        case SM_TO_SM:
                return "SM->SM";
        }
        return "UNKNOWN_DIRECTION";
}

std::string operation_to_string(enum Operation op)
{
        switch (op)
        {
        case MULTIPLICATION:
                return "MUL";
        case ADDITION:
                return "ADD";
        case COMPARAISON:
                return "CMP";
        }
        return "UNKNOWN_OPERATION";
}

std::string MemCopy::to_string() const
{
        return direction_to_string(direction) + ":[" + std::to_string(s_index) + "," + std::to_string(f_index) + "]";
}

Node::Node()
{
        id = -1;
}

Node::Node(int id_) : id(id_)
{
}

Node::~Node()
{
}

void Node::setOperationCount(enum Operation op, int count)
{
        operations.insert(std::make_pair(op, count));
}

int Node::getOperationCount(enum Operation op) const
{
    auto it = operations.find(op);
    if (it != operations.end()) {
        return it->second;
    }
    return 0; // or any default value you deem appropriate
}

// int Node::calculateMemorySize(PlatformParameters& params) 
// {
//         const int size_of_element = sizeof(float);
//         for (MemCopy& memCopy : mem_copies) {
//                 int memCopySize = (memCopy.getFIndex() - memCopy.getSIndex()) * size_of_element;
//                 memory_size += memCopySize;
//         }
//         return memory_size;
// }

// int Node::calculateMemoryCost(PlatformParameters& params, int totalMemorySize)
// {       
//         memory_cost = ((totalMemorySize / params.copy_size) + 1) * params.copy_cost;
//         return memory_cost = memory_cost + params.cost_mem_op * getMemCopyCount();
// }

// int Node::calculateComputationTime(PlatformParameters& params)
// {
//     int add = getOperationCount(ADDITION);
//     int mult = getOperationCount(MULTIPLICATION);
//     int computation_cost = add * params.cost_add_op + mult * params.cost_mul_op;

//     return computation_cost;
// }

// void Node::updateMetrics(PlatformParameters& params) {
//     computation_cost = calculateComputationTime(params);
//     memory_size = calculateMemorySize(params);
//     memory_cost = calculateMemoryCost(params, memory_size);
//     pixels = calculateInputIndex();
// }

// std::vector<int> Node::calculateConvInputIdx(){
//         for (MemCopy& memCopy : mem_copies) {
//                 int numPixel = memCopy.getFIndex() - memCopy.getSIndex();
//                 pixels.reserve(pixels.size() + numPixel);
//                 for (int pixel = memCopy.getSIndex(); pixel <= memCopy.getFIndex(); ++pixel) {
//                 pixels.push_back(pixel);
//                 }
//         }
//         return pixels;
// }

int Node::calculateTotalCost() {
        return computation_cost + memory_cost;
}

int Node::getComputationTime() const {
        return computation_cost;
}

int Node::getMemorySize() const {
        return memory_size;
}

int Node::getMemoryCost() const {
        return memory_cost;
}

std::vector<MemCopy>& Node::getMemCopies() {
        return mem_copies;
}

void Node::addMemCpy(MemCopy &cpy)
{
        mem_copies.push_back(cpy);
}

void Node::display() const
{
        std::cout << "[Node: " << id << " " << std::endl;
        std::cout << "\t"
                  << "[Operations" << std::endl;
        for (auto op : operations)
        {
                std::cout << "\t\t" << operation_to_string(op.first) << ":" << op.second << std::endl;
        }
        std::cout << "\t]" << std::endl;
        std::cout << "\t[Mem copies" << std::endl;
        for (auto mcp : mem_copies)
        {
                std::cout << "\t\t" << mcp.to_string() << std::endl;
        }
        std::cout << "\t]" << std::endl;

        std::cout << "\t[Metrics" << std::endl;
        std::cout << "\t\t" << "Computation Time: " << computation_cost << std::endl;
        std::cout << "\t\t" << "Memory Size: " << memory_size << std::endl;
        std::cout << "\t\t" << "Memory Cost: " << memory_cost << std::endl;
        std::cout << "\t\t" << "Pixels: ";
        for (int pixel : pixels) {
            std::cout << pixel << " ";
        }
        std::cout << std::endl;
        std::cout << "\t]" << std::endl;
        std::cout << " ] " << std::endl;
}

void Node::addChild(Node &child)
{
        children.push_back(child);
}

void Node::printChildren()
{
        std::cout << "[Node" << id << ", Children->";
        for (auto child : children)
        {
                std::cout << child.getID() << ",";
        }
        std::cout << "]" << std::endl;
}

int Node::getID() const
{
        return id;
}

std::vector<MemCopy>::iterator Node::mem_begin()
{
        return mem_copies.begin();
}
std::vector<MemCopy>::iterator Node::mem_end()
{
        return mem_copies.end();
}

int Node::getMemCopyCount()
{
        return mem_copies.size();
}

bool isInterleaving(MemCopy cp1, MemCopy cp2)
{
        //std::cout<<cp1.to_string()<<" "<<cp2.to_string()<<std::endl;
        return (cp1.getSIndex() <= cp2.getFIndex() && cp2.getSIndex() - 1 <= cp1.getFIndex());
}

Node Node::mergeTwoNodes(Node n1, Node n2)
{
        Node merged;
        merged.addChild(n1);
        merged.addChild(n2);
        merged.setOperationCount(MULTIPLICATION, n1.getOperationCount(MULTIPLICATION)+ n2.getOperationCount(MULTIPLICATION));
        merged.setOperationCount(ADDITION, n1.getOperationCount(ADDITION)+ n2.getOperationCount(ADDITION));

        std::vector<MemCopy> merged_memcopies;
        std::vector<MemCopy> final_merged;
        
        merged_memcopies.reserve(n1.getMemCopyCount() + n2.getMemCopyCount()); // Reserve memory for efficiency
        merged_memcopies.insert(merged_memcopies.end(), n1.mem_begin(), n1.mem_end());
        merged_memcopies.insert(merged_memcopies.end(), n2.mem_begin(), n2.mem_end());

        std::sort(merged_memcopies.begin(), merged_memcopies.end(), []( MemCopy &a, MemCopy &b)
                  { return a.getSIndex() < b.getSIndex(); });

        bool stop = false;
        int current_index = 0;
        auto current = merged_memcopies.begin();
        int gap =0;
        while (!stop)
        {
                if (current+gap+1 == merged_memcopies.end())
                {
                        stop = true;
                        final_merged.push_back(*current);

                }
                else
                {                        
                        if (isInterleaving(*current,*(current+1+gap) ))
                        {
                                *current = current->merge(*(current+1+gap));
                                gap++;
                        }
                        else {
                                final_merged.push_back(*current);
                                current+=gap+1;
                                gap=0;
                        }
                }
        }
        for (auto v: final_merged)
        {
                merged.addMemCpy(v);
        }
        return merged;
}

void Node::mergeChildren()
{
        Node n(getID());
        for (auto& child : children) {
        n = mergeTwoNodes(n, child);
        }
        setOperationCount(ADDITION, n.getOperationCount(ADDITION));
        setOperationCount(MULTIPLICATION, n.getOperationCount(MULTIPLICATION));
        setOperationCount(COMPARAISON, n.getOperationCount(COMPARAISON));
        for (auto& memCopy : n.mem_copies) {
                addMemCpy(memCopy);
        }
        
}
