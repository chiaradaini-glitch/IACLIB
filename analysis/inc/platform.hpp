#ifndef PLATFORM_HPP
#define PLATFORM_HPP

#include <iostream>
#include <fstream>

struct PlatformParameters
{
    int core_count;
    int mem_per_core;
    int copy_cost;
    int copy_size;
    int cost_mem_op;
    int cost_mul_op;
    int cost_comp_op;
    int cost_add_op;
    int coalesed_block;
    // int deadline;
    // float intermediate_deadline;
};

bool parsePlatformParameters(const std::string &filename, PlatformParameters &params);
void printPlatformParameters(const PlatformParameters &params);

#endif