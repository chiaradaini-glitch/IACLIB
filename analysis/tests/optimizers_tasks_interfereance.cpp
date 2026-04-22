/*
 * This program performs optimizations on a Convolutional Neural Network (CNN). 
 * We have three optimization processes, and the goal is to compare these three approaches:
 * 
 * 1. **Distributed Optimization - Minimizing Execution Time**: 
 *    This approach minimizes the execution times of the hidden layers, ensuring that 
 *    the last layer before the fully connected layer respects the global deadline.
 * 
 * 2. **Distributed Optimization - Meeting Intermediate Deadlines**: 
 *    In addition to the global deadline, this approach imposes intermediate deadlines 
 *    for each layer to ensure that parts of the computation complete within predefined 
 *    time frames.
 * 
 * 3. **Global Optimization**:
 *    This approach optimizes the entire CNN, aiming to reduce the overall execution time 
 *    while ensuring that all deadlines are met.
 * 
 * Usage:
 * - Ensure the model and parameter files are correctly placed in the specified paths.
 * - Modify the image dimensions, density and timeout values as needed.
 * 
 * Example output:
 * 
 * ---- Image dimension: 10x10x1 -----
 * ---- Global deadline: 1400 -----
 * ---- Optimizer Time Limit: 5 s -----
 * 
 * DISTRIBUTED OPTIMIZATION (HIDDEN LAYERS WITH MINIMIZATION OF EXECUTION TIME)
 * Optimisation Result: Status=SUCCESS. Final Layer=fc1.
 * CNN Execution Time: 1390 < 1400
 * Execution Time: 0.043474 s
 * 
 * DISTRIBUTED OPTIMIZATION (INTERMEDIATE DEADLINE)-----
 * Optimisation Result: Status=SUCCESS. Final Layer=fc1.
 * CNN Execution Time: 1385 < 1400
 * Execution Time: 0.0267837 s
 * 
 * GLOBAL OPTIMIZATION -----
 * Optimisation Result: Status=SUCCESS. Final Layer=fc1.
 * CNN Execution Time: 1399 < 1400
 * Execution Time: 0.192262 s
 */

#include <iostream>
#include <vector>
#include <map>
#include <random>
#include <fstream>
#include <yaml-cpp/yaml.h>
#include <chrono>

#include "../ILPs/inc/global_opt.hpp"
#include "../ILPs/inc/distr_opt_minex.hpp"
#include "../ILPs/inc/distr_opt_interdeadline.hpp"
#include "../ILPs/inc/opt_status.hpp"
#include "../inc/node.hpp"
#include "../inc/node_creation.hpp"
#include "../inc/platform.hpp"
#include "data.h"
#include "tools.h"
#include "atomic_operation_count.hpp"

char model_path[] = "../model/TEST/model_cnn.dat";  // Path to the trained CNN model
char model_parameters_path[] = "../model/TEST/model_parameters_test.csv";  // Path to the CSV file containing model parameters

const int IMAGE_WIDTH = 28;  // Width of the input image (in pixels)
const int IMAGE_HEIGHT = 28;  // Height of the input image (in pixels)
const int IMAGE_DEPTH = 1;  // Depth of the input image (1 for grayscale, 3 for RGB)
const int NB_CLASSES = 2;  // Number of output classes (e.g., 2 for binary classification)

int timeoutSeconds = 3000;  // Timeout setting in seconds
const float DENSITY = 4;  // Density parameter
const int granularity = 1;

int main() {

    PlatformParameters params;
    if (!parsePlatformParameters("../data/param.yaml", params)) {
        std::cerr << "Error parsing file" << std::endl;
    } else {
        //std::cout << "Parameters correctly uploaded" << std::endl;
    }

    DATA3D input;
    initialize_DATA3D(&input, IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_DEPTH);
    CNN *cnn = read_model(model_path, input.shape.height, input.shape.width, input.shape.depth, NB_CLASSES);

    int totalExTime = countMaxExTime(cnn, &input, params);
    // int global_deadline = totalExTime / DENSITY;

    float utilizationTasksInterference = 0.4 * totalExTime;
    int global_deadline = totalExTime - utilizationTasksInterference;

    std::cout << "----- Image dimension: " << input.shape.width << "x" << input.shape.height << "x" << input.shape.depth  << " -----" << std::endl;
    std::cout << "----- Total Available Time: " << totalExTime << " -----" << std::endl;
    std::cout << "----- Global deadline: " << global_deadline << " -----" << std::endl;
    // std::cout << "----- Optimizer Time Limit: " << timeoutSeconds << " s" << " -----" << std::endl;

    std::cout  << std::endl;
    std::cout << "DISTRIBUTED OPTIMIZATION (HIDDEN LAYERS WITH MINIMIZATION OF EXECUTION TIME)" << std::endl;
    auto start_time_distributed = std::chrono::high_resolution_clock::now();
    OptimisationResult minex_result = distributedOptimisationMinExTime(cnn, params, &input, global_deadline, timeoutSeconds, granularity);
    auto end_time_distributed = std::chrono::high_resolution_clock::now();

    std::cout << minex_result << std:: endl;

    if (minex_result.status == SUCCESS) {
        std::cout << "CNN Execution Time: " << minex_result.executionTime << " < " << global_deadline << std::endl;
        std::chrono::duration<double> elapsed_seconds_distributed = end_time_distributed - start_time_distributed;
        std::cout << "Execution Time: " << elapsed_seconds_distributed.count() << " s" << std::endl;
    }

    // std::cout << std::endl;
    // std::cout << "DISTRIBUTED OPTIMIZATION (INTERMEDIATE DEADLINE)" << std::endl;
    // auto start_time_distributed_interdeadline = std::chrono::high_resolution_clock::now();
    // OptimisationResult interDeadline_result = distributedOptimisationInterDeadline(cnn, params, &input, global_deadline, timeoutSeconds);
    // auto end_time_distributed_interdeadline = std::chrono::high_resolution_clock::now();

    // std::cout << interDeadline_result << std:: endl;

    // if (interDeadline_result.status == SUCCESS) {
    //     std::cout << "CNN Execution Time: " << interDeadline_result.executionTime << " < " << global_deadline << std::endl;
    //     std::chrono::duration<double> elapsed_seconds_distributed_interdeadline = end_time_distributed_interdeadline - start_time_distributed_interdeadline;
    //     std::cout << "Execution Time: " << elapsed_seconds_distributed_interdeadline.count() << " s" << std::endl;
    // }

    std::cout << std::endl;
    std::cout << "GLOBAL OPTIMIZATION" << std::endl;
    auto start_time_global = std::chrono::high_resolution_clock::now();
    OptimisationResult global_result = globalOptimisation(cnn, params, &input, global_deadline, timeoutSeconds, granularity);
    auto end_time_global = std::chrono::high_resolution_clock::now();

    std::cout << global_result << std:: endl;

    if (global_result.status == SUCCESS) {
        std::cout << "CNN Execution Time: " << global_result.executionTime << " < " << global_deadline << std::endl;
        std::chrono::duration<double> elapsed_seconds_global = end_time_global - start_time_global;
        std::cout << "Execution Time: " << elapsed_seconds_global.count() << " s" << std::endl;
    }

    free_DATA3D(&input);
    
    return 0;
}