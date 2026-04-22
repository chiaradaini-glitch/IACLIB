#include <iostream>
#include <vector>
#include <map>
#include <random>
#include <fstream>
#include <yaml-cpp/yaml.h>
#include <chrono>
#include <iomanip>
#include <filesystem>

#include "../ILPs/inc/global_opt.hpp"
#include "../ILPs/inc/distr_opt_minex.hpp"
#include "../ILPs/inc/distr_opt_interdeadline.hpp"
#include "../inc/node.hpp"
#include "../inc/node_creation.hpp"
#include "../inc/platform.hpp"
#include "data.h"
#include "tools.h"
#include "atomic_operation_count.hpp"

char model_path[] = "../model/LeNet5/LeNet5_model.dat"; // Path to the trained CNN model
const int IMAGE_DEPTH = 1; // Depth of the input image (1 for grayscale, 3 for RGB)
const int NB_CLASSES = 10;  // Number of output classes (e.g., 2 for binary classification)

int timeoutSeconds = 3000;  // Timeout setting in seconds
const float DENSITY = 2;  // Density parameter
const int granularity = 4;

int main() {

    // Extract model name from the model path
    std::string model_path_str(model_path);
    size_t last_slash_pos = model_path_str.find_last_of('/');
    size_t last_dot_pos = model_path_str.find_last_of('.');
    std::string model_name = model_path_str.substr(last_slash_pos + 1, last_dot_pos - last_slash_pos - 1);

    std::string folder_path = "../results/"; 
    std::filesystem::create_directories(folder_path);

    // Construct the CSV filename using the model name
    std::string csv_filename = folder_path + model_name + "_execution_times_imagedim.csv";
    std::ofstream csv_file(csv_filename);
    csv_file << "Dimension,DistributedOptimization,GlobalOptimization\n";

    PlatformParameters params;
    if (!parsePlatformParameters("../data/param.yaml", params)) {
        std::cerr << "Error parsing YAML file" << std::endl;
        return 1; // Exit with an error code
    }

    for (int dimension = 5; dimension <= 50; dimension += 10) {

        DATA3D input;
        initialize_DATA3D(&input, dimension, dimension, IMAGE_DEPTH);

        CNN *cnn = read_model(model_path, input.shape.height, input.shape.width, input.shape.depth, NB_CLASSES);

        int totalExTime = countMaxExTime(cnn, &input, params);
        int global_deadline = totalExTime / DENSITY;

        std::cout << "----- Image dimension: " << input.shape.width << "x" << input.shape.height << "x" << input.shape.depth  << " -----" << std::endl;

        std::cout  << std::endl;
        std::cout << "DISTRIBUTED OPTIMIZATION (HIDDEN LAYERS WITH MINIMISATION OF EXECUTION TIME)" << std::endl;
        auto start_time_distributed = std::chrono::high_resolution_clock::now();
        OptimisationResult minex_result = distributedOptimisationMinExTime(cnn, params, &input, global_deadline, timeoutSeconds, granularity);
        auto end_time_distributed = std::chrono::high_resolution_clock::now();

        std::cout << minex_result << std:: endl;
        std::chrono::duration<double> elapsed_seconds_distributed;

        if (minex_result.status == SUCCESS) {
            std::cout << "CNN Execution Time: " << minex_result.executionTime << " < " << global_deadline << std::endl;
            elapsed_seconds_distributed = end_time_distributed - start_time_distributed;
            std::cout << "Execution Time: " << elapsed_seconds_distributed.count() << " s" << std::endl;
        }

        // std::cout << std::endl;
        // std::cout << "DISTRIBUTED OPTIMIZATION (INTERMEDIATE DEADLINE)" << std::endl;
        // auto start_time_distributed_interdeadline = std::chrono::high_resolution_clock::now();
        // OptimisationResult interDeadline_result = distributedOptimisationInterDeadline(cnn, params, &input, global_deadline, timeoutSeconds);
        // auto end_time_distributed_interdeadline = std::chrono::high_resolution_clock::now();

        // std::cout << interDeadline_result << std:: endl;
        // std::chrono::duration<double> elapsed_seconds_distributed_interdeadline;

        // if (interDeadline_result.status == SUCCESS) {
        //     std::cout << "CNN Execution Time: " << interDeadline_result.executionTime << " < " << global_deadline << std::endl;
        //     elapsed_seconds_distributed_interdeadline = end_time_distributed_interdeadline - start_time_distributed_interdeadline;
        //     std::cout << "Execution Time: " << elapsed_seconds_distributed_interdeadline.count() << " s" << std::endl;
        // }

        std::cout << std::endl;
        std::cout << "GLOBAL OPTIMIZATION" << std::endl;
        auto start_time_global = std::chrono::high_resolution_clock::now();
        OptimisationResult global_result = globalOptimisation(cnn, params, &input, global_deadline, timeoutSeconds, granularity);
        auto end_time_global = std::chrono::high_resolution_clock::now();

        std::cout << global_result << std:: endl;
        std::chrono::duration<double> elapsed_seconds_global;

        if (global_result.status == SUCCESS) {
            std::cout << "CNN Execution Time: " << global_result.executionTime << " < " << global_deadline << std::endl;
            elapsed_seconds_global = end_time_global - start_time_global;
            std::cout << "Execution Time: " << elapsed_seconds_global.count() << " s" << std::endl;
        }

        // Write results to CSV file
        csv_file << dimension << ","
                 << minex_result.status << "," << elapsed_seconds_distributed.count() << ","
                 << global_result.status << "," << elapsed_seconds_global.count() << "\n";
    }

    csv_file.close();
    return 0;
}