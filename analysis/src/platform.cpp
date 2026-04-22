#include <iostream>
#include <fstream>
#include <yaml-cpp/yaml.h>

#include "../inc/node.hpp"
#include "../inc/platform.hpp"
#include "data.h"
#include "tools.h"

bool parsePlatformParameters(const std::string &filename, PlatformParameters &params)
{
    try
    {
        YAML::Node config = YAML::LoadFile(filename);

        params.core_count = config["platform"]["core_count"].as<int>();
        params.mem_per_core = config["platform"]["mem_per_core"].as<int>();
        params.copy_cost = config["platform"]["copy_cost"].as<int>();
        params.copy_size = config["platform"]["copy_size"].as<int>();
        params.cost_mem_op = config["platform"]["cost_mem_op"].as<int>();
        params.cost_mul_op = config["platform"]["cost_mul_op"].as<int>();
        params.cost_comp_op = config["platform"]["cost_comp_op"].as<int>();
        params.cost_add_op = config["platform"]["cost_add_op"].as<int>();
        params.coalesed_block = config["platform"]["coalesed_block"].as<int>();
        // params.deadline = config["platform"]["deadline"].as<int>();
        // params.intermediate_deadline = config["platform"]["intermediate_deadline"].as<float>();

        return true;
    }
    catch (const YAML::Exception &e)
    {
        std::cerr << "Error parsing YAML file: " << e.what() << std::endl;
        return false;
    }
}

void printPlatformParameters(const PlatformParameters &params)
{
    std::cout << "Core Count: " << params.core_count << std::endl;
    std::cout << "Memory per Core: " << params.mem_per_core << std::endl;
    std::cout << "Copy Cost: " << params.copy_cost << std::endl;
    std::cout << "Copy Size: " << params.copy_size << std::endl;
    std::cout << "Cost per Memory Operation: " << params.cost_mem_op << std::endl;
    std::cout << "Cost per Multiplication Operation: " << params.cost_mul_op << std::endl;
    std::cout << "Cost per Comparison Operation: " << params.cost_comp_op << std::endl;
    std::cout << "Cost per Addition Operation: " << params.cost_add_op << std::endl;
    // std::cout << "Deadline: " << params.deadline << std::endl;
    // std::cout << "Intermediate Deadline: " << params.intermediate_deadline << std::endl;

}