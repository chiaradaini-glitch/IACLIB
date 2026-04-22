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
char model_path[] = "../model/TEST/ResNet-8.dat";
// char model_path[] = "../model/TEST/MCUnet-tiny.dat";
// char model_path[] = "../model/TEST/MobileNet1.dat";
// char model_path[] = "../model/TEST/DS-CNN.dat";
// char model_path[] = "../model/Micronets/kws_micronet_s.dat";  // Path to the trained CNN model
// char model_path[] = "../model/Micronets/kws_micronet_m.dat";  // Path to the trained CNN model

// char model_parameters_path[] = "../model/TEST/model_parameters_test.csv";  // Path to the CSV file containing model parameters
const int IMAGE_WIDTH = 32;  // Width of the input image (in pixels)
const int IMAGE_HEIGHT = 32;  // Height of the input image (in pixels)
const int IMAGE_DEPTH = 3;  // Depth of the input image (1 for grayscale, 3 for RGB)
const int NB_CLASSES = 10;  // Number of output classes (e.g., 2 for binary classification)

const int DEADLINE = 170000;
const int PERIOD = 170000;

int main() {
    PlatformParameters params;
    if (!parsePlatformParameters("../data/params_aurix.yaml", params)) {
        std::cerr << "[Error] Failed to parse platform parameters file.\n";
        return 1;
    }

    std::ofstream csv_file("ResNet_concurrency_minimum_deadline.csv");
    csv_file << "deadline,optimization_status,num_horizontal_partitions,encoding_duration,scheduling_duration\n";

    DATA3D input;
    initialize_DATA3D(&input, IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_DEPTH);
    std::cout << "[Info] Input image initialized with shape "
              << input.shape.height << "x" << input.shape.width << "x" << input.shape.depth << ".\n";

    CNN* cnn = read_model(model_path, input.shape.height, input.shape.width, input.shape.depth, NB_CLASSES);

    int deadline = DEADLINE; // Initial deadline
    int period = PERIOD; // Initial period
    OptimisationResult opt_result;

    auto encoding_duration = 0;
    auto scheduling_duration = 0;

    while (opt_result.status != INFEASIBLE) {
        opt_result.status = INFEASIBLE;
        opt_result.executionTime = 0;

        auto [numLayers, numFCLayers] = countLayers(cnn);
        std::cout << "[Info] Model contains " << numLayers << " total layers.\n";

        std::cout << "Deadline: " << deadline << " ms\n";
        int numHorPartitions = 1;
        int numVerPartitions = 1;

        // Ratios for disturbance task periods relative to the main task's deadline.
        const std::vector<double> period_ratios = {
            // 5 tasks with shorter periods
            0.70, 0.75, 0.80, 0.85, 0.90,
            // 5 tasks with longer periods
            1.1, 1.2, 1.3, 1.4, 1.5
        };

        // Define 10 WCETs, one for each disturbance task.
        const std::vector<utime_t> disturbance_wcets = {
            500, 400, 600, 300, 700,
            800, 600, 900, 500, 1000
        };

        // const utime_t e2e = 10000;
        // const utime_t per = 10000;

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

        // =======================================================================
        // ▼▼▼ DYNAMIC DISTURBANCE TASK GENERATION ▼▼▼
        // =======================================================================
        std::vector<TGraph::TaskGraph<Phase>> disturbance_graphs;

        for (size_t i = 0; i < period_ratios.size(); ++i) {
            // Calculate the dynamic period and deadline
            utime_t period = static_cast<utime_t>(deadline * period_ratios[i]);
            utime_t wcet = disturbance_wcets[i];
            utime_t e2e_deadline = period;

            if (wcet >= period) {
                continue; // Skip impossible tasks
            }

            // Create the task object
            Phase task(wcet, e2e_deadline, period);
            task.set_input_size(250);
            task.set_output_size(900);
            task.set_stack_size(45);

            // Create a temporary vector for the single task
            std::vector<Phase> single_task_vector = {task};

            // Call the TaskGraph constructor with the correct 4 arguments
            TGraph::TaskGraph<Phase> tg(single_task_vector.begin(),
                                        single_task_vector.end(),
                                        period,
                                        e2e_deadline);

            disturbance_graphs.push_back(tg);
        }
        // =======================================================================
        // ▲▲▲ END OF DISTURBANCE TASK GENERATION ▲▲▲
        // =======================================================================

        while (opt_result.status != SUCCESS) {
            if (numHorPartitions > 5) {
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
                tasksTuple = convertPartitionsToTasks(cnn, partitions, deadline, deadline);
                tasks = std::get<0>(tasksTuple);
            } catch (const std::exception& e){
                std::cerr << "[Error] Failed to convert partitions to tasks.\n";
                opt_result.status = INFEASIBLE;
                ++numHorPartitions;
                numVerPartitions = numLayers;
                continue;  // Skip to the next iteration
            }

            // std::cout << "[Step] Building task graph...\n";
            TGraph::TaskGraph<Phase> tg(tasks.begin(), tasks.end(), deadline, deadline);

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

                for (auto& core : tcore) {
                    std::cerr << "  Core ID " << core.get_id()
                            << " - SP Mem: " << core.get_mem_usage(SP_MEM)
                            << "/" << core.get_sp_mem_size()
                            << ", LOCAL Mem: " << core.get_mem_usage(LOCAL_MEM)
                            << "/" << core.get_local_mem_size()
                            << " - Utilization: " << core.get_util() * 100.0 << "%\n";
                }

                for (auto& it : disturbance_graphs) {
                    dag_aer_best_fit(it, tcore.begin(), tcore.end(), 0.9);
                }

                double slope = 0.06;
                double intercept = 1.6863;

                auto memory_function = [=](int bytes) -> double {
                    return slope * bytes + intercept;
                };
                std::cout << "[Step] Inserting memory tasks...\n";
                AER::insert_memory_tasks(tg, memory_function);

                for (auto& it : disturbance_graphs) {
                    AER::insert_memory_tasks(it, memory_function);
                }

                // {
                //     TG2Dot out("dag_no_encoding.dot"); 
                //     out.DAG_AER_to_dot(tg);
                //     // std::cout << "[Output] DAG without encoding written to 'dag_no_encoding.dot'.\n";
                // }

                try {
                    std::cout << "[Step] Applying proportional encoding...\n";

                    // auto start = std::chrono::high_resolution_clock::now();

                    auto encoding_start = std::chrono::high_resolution_clock::now();
                    // aer_deadline_encoding(tg, tcore, 1.0);
                    tg_encode_order(tg);
                    distribute_surplus_slack(tg);
                    auto encoding_end = std::chrono::high_resolution_clock::now();
                    encoding_duration = std::chrono::duration_cast<std::chrono::milliseconds>(encoding_end - encoding_start).count();
                    for (auto& it : disturbance_graphs) {
                        TGraph::tg_encode_proportional(it);
                    }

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
                    for (auto& it : disturbance_graphs) {
                        AER::DMA_allocation(tcore, it, 0.8);
                    }
                } catch (const std::exception& e) {
                    std::cerr << "[Error] DMA allocation failed: " << e.what() << "\n";
                    opt_result.status = INFEASIBLE;
                    ++numHorPartitions;
                    numVerPartitions = numLayers;
                    continue;
                }

                // {
                //     TG2Dot out("output_NEW.dot"); 
                //     out.DAG_AER_to_dot(tg);
                // }

                // auto tg_vec = std::vector{tg};
                // auto ast = TGraph::task_graph_to_ast(tg_vec);            
                // ast_to_json(ast, "output_NEW.json");

                // std::cout << "Task Graph Details:\n";
                // for (auto& task : tg) {
                //     std::cout << "  Task ID: " << task.get_id() 
                //                 << ", Core ID: " << task.get_proc()
                //                 << ", WCET: " << task.get_wcet() 
                //                 << ", Predecessors: ";
                //         for (auto& pred : task.get_predecessors()) {
                //             std::cout << pred << " ";
                //             std::cout << " (cost: " << tg.get_cost(pred, task.get_id()) << "); ";
                //         }
                //         std::cout << "\n";
                    // }


                // FUNZIONE CHE CALCOLA IL WCET DEL DAG
                int wcet = wcet_dag(tg);
                std::cout << "[Info] Total WCET of the DAG: " << wcet << " ms\n";

                std::cout << "[Step] Scheduling DAG...\n";
                try {
                    std::vector<DAG_AER> v = {tg};
                    for (auto& it : disturbance_graphs) {
                        v.push_back(it);
                    }
                    auto scheduling_start = std::chrono::high_resolution_clock::now();
                    auto result = dag_aer_analysis(v.begin(), v.end(), tcore);
                    auto scheduling_end = std::chrono::high_resolution_clock::now();
                    scheduling_duration = std::chrono::duration_cast<std::chrono::milliseconds>(scheduling_end - scheduling_start).count();
                    // std::cout << "[Timing] Scheduling took " << scheduling_duration << " ms\n";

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

                        std::ofstream core_stats_file("ResNet_concurrency_core_stats.csv", std::ios::app); // append mode

                        if (core_stats_file.tellp() == 0) {  // write headers if file is empty
                            core_stats_file << "deadline,core_id,sp_mem_used,sp_mem_total,local_mem_used,local_mem_total,utilization_percent,encoding_ms,scheduling_ms\n";
                        }

                        for (auto& core : tcore) {
                            core_stats_file
                                << deadline << ","
                                << core.get_id() << ","
                                << core.get_mem_usage(SP_MEM) << ","
                                << core.get_sp_mem_size() << ","
                                << core.get_mem_usage(LOCAL_MEM) << ","
                                << core.get_local_mem_size() << ","
                                << core.get_util() * 100.0 << "\n";
                        }

                        core_stats_file.close();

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
        
        deadline -= 10000; // Decrease deadline for next iteration
        csv_file
            << deadline << ","
            << (opt_result.status == SUCCESS ? "SUCCESS" : "INFEASIBLE") << ","
            << numHorPartitions << "\n"
            << encoding_duration << "," << scheduling_duration << "\n";
    }
    csv_file.close();

    std::cout << std::endl;

    return 0;
}
