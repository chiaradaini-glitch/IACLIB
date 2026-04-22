#include <iostream>
#include <vector>
#include <map>
#include <random>
#include <fstream>
#include <yaml-cpp/yaml.h>
#include <chrono>
#include "../inc/node.hpp"
#include "../inc/node_creation.hpp"
#include "../inc/platform.hpp"
#include "data.h"
#include "tools.h"
#include "atomic_operation_count.hpp"
#include "../inc/output_creator.hpp"
#include "../heuristic/inc/heuristic.hpp"
#include "../inc/opt_status.hpp"
#include "../heuristic/inc/partitioning.hpp"
#include "../heuristic/inc/task_creating.hpp"
#include <chrono>

#include <task/task_models.hpp>
#include <task/has_processor.hpp>
#include <edf/dbf_analysis.hpp>
#include <tgraph/task_graph.hpp>
#include <tgraph/prec_encoding.hpp>
#include <task/task.hpp>
#include <task/exceptions.hpp>
#include <task/has_processor.hpp>
#include <aer/has_spcore.hpp>
#include <aer/dag_aer.hpp>
#include <partitioned/partition.hpp>
#include <task/has_property.hpp>
#include <task/task_models.hpp>
#include <task/task_utility.hpp>
#include <aer/tg_dot.hpp>
#include <aer/tricore.hpp>

// JSON Parsing 
#include <ast/ast.hpp>
#include <ast/ast_element.hpp>
#include <ast/exceptions.hpp>
#include <parser/ast_json.hpp>

using namespace std;
using namespace Scan;
using namespace Scan::AER;
using namespace Scan::TGraph;

using Phase = TaskEx<Task, HasOffset, HasProperty<int>, HasSPCore, HasPredecessor>;

// char model_path[] = "../model/TEST/model_cnn.dat";  // Path to the trained CNN model
// char model_path[] = "../results/cnn_configs/cnn_config_02.dat";  // Path to the trained CNN model
// char model_path[] = "../model/TEST/ResNet-8.dat";
char model_path[] = "../model/TEST/MCUnet-tiny.dat";

// char model_parameters_path[] = "../model/TEST/model_parameters_test.csv";  // Path to the CSV file containing model parameters
const int IMAGE_WIDTH = 84;  // Width of the input image (in pixels)
const int IMAGE_HEIGHT = 84;  // Height of the input image (in pixels)
const int IMAGE_DEPTH = 3;  // Depth of the input image (1 for grayscale, 3 for RGB)
const int NB_CLASSES = 10;  // Number of output classes (e.g., 2 for binary classification)

const int DEADLINE = 120000; // One frame every 120ms
const int PERIOD = 120000; // One frame every 120ms

int main() {
    PlatformParameters params;
    if (!parsePlatformParameters("../data/params_aurix.yaml", params)) {
        std::cerr << "[Error] Failed to parse platform parameters file.\n";
        return 1;
    }

    std::ofstream csv_file("summary_results.csv");
    csv_file << "image_height,image_width,optimization_status,num_horizontal_partitions\n";

    int numHorPartitions = 1;
    int numVerPartitions = 1;
    OptimisationResult opt_result;

    for (int image_dim : {24, 32, 48, 64, 84, 96, 128}) {
        int image_height = image_dim;
        int image_width = image_dim;
        int image_depth = 3; // RGB
        DATA3D input;
        initialize_DATA3D(&input, image_height, image_width, image_depth);
        std::cout << "[Info] Input image initialized with shape "
                << input.shape.height << "x" << input.shape.width << "x" << input.shape.depth << ".\n";

        CNN* cnn = read_model(model_path, input.shape.height, input.shape.width, input.shape.depth, NB_CLASSES);

        opt_result.status = INFEASIBLE;
        opt_result.executionTime = 0;

        auto [numLayers, numFCLayers] = countLayers(cnn);
        std::cout << "[Info] Model contains " << numLayers << " total layers.\n";

        numHorPartitions = 1;
        numVerPartitions = 1;

        // const utime_t e2e = 5000;
        // const utime_t per = 5000;

        // std::vector<utime_t> wcets = {500, 400, 300, 400, 400, 500};

        // std::vector<Phase> disturbance_tasks;
        // for (auto wcet : wcets) {
        //     Phase t(wcet, e2e, per);
        //     t.set_input_size(250);
        //     t.set_output_size(900);
        //     t.set_stack_size(45);
        //     disturbance_tasks.push_back(t);
        // }

        // std::vector<TGraph::TaskGraph<Phase>> disturbance_graphs;
        // for (auto& t : disturbance_tasks) {
        //     std::vector<Phase> single_task = {t};  // Wrap task into a vector
        //     TGraph::TaskGraph<Phase> tg(single_task.begin(), single_task.end(), e2e, per);
        //     disturbance_graphs.push_back(tg);
        // }

        while (opt_result.status != SUCCESS) {
            if (numHorPartitions > params.core_count) {
                std::cout << "[Stop] Maximum number of horizontal partitions reached (" 
                        << numHorPartitions << "). Terminating search.\n";
                break;
            }

            std::vector<SPCore<Phase>> processors;
            for (int i = 0; i < params.core_count; ++i) {
                processors.emplace_back(i, params.mem_per_core, params.mem_per_core);
            }
            TriCore tcore(processors.begin(), processors.end(), 50000);

            std::cout << "\n[Step] Attempting partitioning with "
                    << numHorPartitions << " horizontal cuts...\n";

            std::vector<Partition> partitions;

            try{
                partitions = heuristicPartitioning(cnn, params, &input, numVerPartitions, numHorPartitions);
                std::cout << "[Step] Heuristic partitioning completed.\n";
            } catch (const std::exception& e) {
                std::cerr << "[Error] Partitioning failed: " << e.what() << "\n";
                return 1;
            }

            std::cout << "[Step] Translating partitions to tasks...\n";
            std::tuple<std::vector<MyTask>, std::vector<LayerTaskCorrespondence>> tasksTuple;
            std::vector<Phase> tasks;
            try {
                tasksTuple = convertPartitionsToTasks(cnn, partitions, DEADLINE, PERIOD);
                tasks = std::get<0>(tasksTuple);
            } catch (const std::exception& e){
                std::cerr << "[Error] Failed to convert partitions to tasks.\n";
                opt_result.status = INFEASIBLE;
                ++numHorPartitions;
                numVerPartitions = numLayers;
                continue;  // Skip to the next iteration
            }

            // std::cout << "Tasks: " << "\n";
            // for (const auto& task : tasks) {
            //     std::cout << "  Task ID: " << task.get_id() 
            //               << ", input size: " << task.get_input_size()
            //               << ", output size: " << task.get_output_size()
            //               << ", stack size: " << task.get_stack_size()
            //               << ", wcet: " << task.get_wcet()
            //               << ", Predecessors: ";
            //                 auto preds = task.get_predecessors();
            //                 for (const auto& pred : preds) {
            //                     std::cout << pred << " ";
            //                 }
            //     std::cout << "\n";
            // }

            // std::cout << "[Step] Building task graph...\n";
            TGraph::TaskGraph<Phase> tg(tasks.begin(), tasks.end(), DEADLINE, PERIOD);

            // std::cout << "Task Graph Details:\n";
            // for (auto& task : tg) {
            //     std::cout << "  Task ID: " << task.get_id() 

            //                 << ", WCET: " << task.get_wcet() 
            //                 << ", Input Size: " << task.get_input_size() 
            //                 << ", Output Size: " << task.get_output_size() 
            //                 << ", Stack Size: " << task.get_stack_size() 
            //                 << ", Predecessors: ";
            //         for (auto& pred : task.get_predecessors()) {
            //             std::cout << pred << " ";
            //             std::cout << " (cost: " << tg.get_cost(pred, task.get_id()) << "); ";
            //         }
            //         std::cout << "\n";
            //     }

            // createJSON(tg, tasksTuple, "output_no_allocation.json");

            try {
                std::cout << "[Step] Allocating tasks to cores...\n";
                dag_aer_worst_fit(tg, tcore.begin(), tcore.end(), 0.9);

                // for (auto& it : disturbance_graphs) {
                //     dag_aer_best_fit(it, tcore.begin(), tcore.end(), 0.9);
                // }

                // std::cout << "Task Graph Details:\n";
                // for (auto& task : tg) {
                //     std::cout << "  Task ID: " << task.get_id() 
                //                 << ", Processor ID: " << task.get_proc()
                //                 << ", WCET: " << task.get_wcet() 
                //                 << ", Input Size: " << task.get_input_size() 
                //                 << ", Output Size: " << task.get_output_size() 
                //                 << ", Stack Size: " << task.get_stack_size() 
                //                 << ", Predecessors: ";
                //         for (auto& pred : task.get_predecessors()) {
                //             std::cout << pred << " ";
                //             std::cout << " (cost: " << tg.get_cost(pred, task.get_id()) << "); ";
                //         }
                //         std::cout << "\n";
                //     }

                double slope = 0.06;
                double intercept = 1.6863;

                auto memory_function = [=](int bytes) -> double {
                    return slope * bytes + intercept;
                };
                std::cout << "[Step] Inserting memory tasks...\n";
                AER::insert_memory_tasks(tg, memory_function);

                // for (auto& it : disturbance_graphs) {
                //     AER::insert_memory_tasks(it, memory_function);
                // }

                {
                    TG2Dot out("dag_no_encoding.dot"); 
                    out.DAG_AER_to_dot(tg);
                    // std::cout << "[Output] DAG without encoding written to 'dag_no_encoding.dot'.\n";
                }

                // auto tg_vec = std::vector{tg};
                // auto ast = TGraph::task_graph_to_ast(tg_vec);            
                // ast_to_json(ast, "output_encoding_fail.json");

                try {
                    std::cout << "[Step] Applying proportional encoding...\n";

                    // auto start = std::chrono::high_resolution_clock::now();

                    TGraph::tg_encode_wu(tg);
                    // for (auto& it : disturbance_graphs) {
                    //     TGraph::tg_encode_proportional(it);
                    // }

                    // auto end = std::chrono::high_resolution_clock::now();
                    // auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

                    // std::cout << "[Timing] Proportional encoding took " << duration << " ms\n";

                    // FICHIER POUR JULIEN
                    
                } catch (const std::exception& e) {
                    std::cerr << "[Error] Proportional encoding failed: " << e.what() << "\n";
                    opt_result.status = INFEASIBLE;
                    ++numHorPartitions;
                    numVerPartitions = numLayers;
                    continue;
                }

                std::cout << "[Step] Allocating DMA transfers...\n";
                try{
                    AER::DMA_allocation(tcore, tg, 0.8);
                    // for (auto& it : disturbance_graphs) {
                    //     AER::DMA_allocation(tcore, it, 0.8);
                    // }
                } catch (const std::exception& e) {
                    std::cerr << "[Error] DMA allocation failed: " << e.what() << "\n";
                    opt_result.status = INFEASIBLE;
                    ++numHorPartitions;
                    numVerPartitions = numLayers;
                    continue;
                }

                {
                    TG2Dot out("dag_encoding.dot"); 
                    out.DAG_AER_to_dot(tg);
                    // std::cout << "[Output] Encoded DAG written to 'dag_encoding.dot'.\n";
                }

                std::cout << "[Step] Scheduling DAG...\n";
                try {
                    std::vector<DAG_AER> v = {tg};
                    // for (auto& it : disturbance_graphs) {
                    //     v.push_back(it);
                    // }
                    auto result = dag_aer_analysis(v.begin(), v.end(), tcore);

                    if (std::get<0>(result)) {
                        opt_result.status = SUCCESS;
                        std::cout << "     [SUCCESS] Scheduling successful.\n";
                        for (auto& core : tcore) {
                            std::cerr << "  Core ID " << core.get_id()
                                    << " - SP Mem: " << core.get_mem_usage(SP_MEM)
                                    << "/" << core.get_sp_mem_size()
                                    << ", LOCAL Mem: " << core.get_mem_usage(LOCAL_MEM)
                                    << "/" << core.get_local_mem_size()
                                    << " - Utilization: " << core.get_util() * 100.0 << "%\n";
                        }
                                            std::cout << "[Done] Optimization completed successfully.\n";

                    } else {
                        std::cout << "     [FAILURE] Scheduling failed. "
                                << "Core on which the scheduling failed: "
                                << std::get<1>(result) << "\n"
                                << "Miss deadline: "
                                << std::get<2>(result) << "\n";

                        opt_result.status = INFEASIBLE;
                        ++numHorPartitions;
                        numVerPartitions = numLayers;
                        
                    }
                } catch (const std::exception& e) {
                    std::cerr << "[Warning] Scheduling failed: " << e.what() << "\n";
                }

                // std::cout << "[Step] Generating JSON output...\n";
                createJSON(tg, tasksTuple, "output.json");
                // std::cout << "[Output] JSON file written to 'output.json'.\n";

                free_DATA3D(&input);

            } catch (const Scan::NoCandidateProcessor& e) {
                std::cerr << "[Warning] Core allocation failed with "
                        << numHorPartitions << " horizontal partitions.\n";
                            std::cerr << "[Reason] " << e.what() << "\n";

                                std::cerr << "\n[Core Memory Usage]\n";
                for (auto& core : tcore) {
                    std::cerr << "  Core ID " << core.get_id()
                            << " - SP Mem: " << core.get_mem_usage(SP_MEM)
                            << "/" << core.get_sp_mem_size()
                            << ", LOCAL Mem: " << core.get_mem_usage(LOCAL_MEM)
                            << "/" << core.get_local_mem_size()
                            << " - Utilization: " << core.get_util() * 100.0 << "%\n";

                }
                opt_result.status = INFEASIBLE;
                ++numHorPartitions;
                numVerPartitions = numLayers;
            }
        }
        csv_file 
            << image_height << ","
            << image_width << ","
            << (opt_result.status == SUCCESS ? "SUCCESS" : "INFEASIBLE") << ","
            << numHorPartitions << "\n";
    }

    csv_file.close();

    std::cout << std::endl;

    return 0;
}
