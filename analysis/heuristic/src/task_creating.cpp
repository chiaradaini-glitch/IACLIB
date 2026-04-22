#include "../inc/task_creating.hpp"

const double REGRESSION_SLOPE_CONV = 1.25;
const double REGRESSION_INTERCEPT_CONV = -27.2571;
const double REGRESSION_SLOPE_POOL = 0.6850;
const double REGRESSION_INTERCEPT_POOL = -10.5960;
const double REGRESSION_SLOPE_FC = 1.5106;

std::tuple<std::vector<MyTask>, std::vector<LayerTaskCorrespondence>> convertPartitionsToTasks(CNN *cnn, std::vector<Partition>& partitions, int deadline, int period){
// std::vector<MyTask> convertPartitionsToTasks(CNN *cnn, std::vector<Partition>& partitions) {
    std::vector<MyTask> tasks;

    std::vector<LayerTaskCorrespondence> layer_task_correspondences;
    // First step: Create tasks and build layer-to-task mapping
    for (auto it = partitions.rbegin(); it != partitions.rend(); ++it) {
        auto& partition = *it;

        for (auto layer_it = partition.layers.begin(); layer_it != partition.layers.end(); ++layer_it) {
            auto& layerData = *layer_it;

            int total_operation = 0;
            for (auto& node : layerData.node_map) {
                total_operation += node.second.operation_indices.size();
            }

            double execution_time = 0.0;

            execution_time = REGRESSION_SLOPE_CONV * total_operation;
            if (layerData.layer->type == CONVOLUTION) {
                execution_time = REGRESSION_SLOPE_CONV * total_operation;
            } else if (layerData.layer->type == POOLING) {
                execution_time = REGRESSION_SLOPE_POOL * total_operation;
            } else if (layerData.layer->type == FC) {
                for (const auto& [node_id, node_info] : layerData.node_map) {
                    execution_time += node_info.pixels.size()/5 * REGRESSION_SLOPE_FC;
                }
            } else {
                std::cerr << "Unknown layer type: " << layerData.layer->type << std::endl;
                continue; // Skip unknown layer types
            }

            // std::cout << "[Info] Layer ID: " << layerData.id 
            //             << ", Layer Name: " << layerData.layer->name 
            //             << ", Total Operations: " << total_operation
            //             << ", Execution Time: " << execution_time << " ms\n";

            int bytes_per_pixel = sizeof(float);
            MyTask task(execution_time, deadline, period);
            task.set_local_wcet(execution_time);
            // task.set_output_size(layerData.node_map.size() * bytes_per_pixel);
            task.set_output_size(layerData.node_map.size());
            int input_size = 0;
            std::unordered_set<int> pixels;

            for (const auto& [node_id, node_info] : layerData.node_map) {
                for (int pixel : node_info.pixels) {
                    auto [_, inserted] = pixels.insert(pixel);
                    if (inserted) {
                        input_size += 1;
                    }
                }
            }

            task.set_input_size(input_size);
            tasks.push_back(task);
            layerData.task_id = task.get_id();
            layer_task_correspondences.push_back({layerData, task});
        }
    }

    // std::cout << "=== Task Creation Details ===\n";
    // for (const auto& current_pair : layer_task_correspondences) {
    //     const LayerData& layerData = current_pair.layerInfo;
    //     const MyTask& task = current_pair.task;

    //     std::cout << "Layer ID: " << layerData.id 
    //                 << ", Layer Name: " << layerData.layer->name
    //               << ", Task ID: " << task.get_id() 
    //               << ", WCET: " << task.get_wcet() 
    //             //   << ", Input Size: " << task.get_input_size() 
    //             //   << ", Output Size: " << task.get_output_size() 
    //               << "\n";
    // }
    // std::cout << "===========================\n\n";

    // Second step: Add predecessors ROW-PIXEL
    for (auto& current_pair : layer_task_correspondences) {
        LayerData& layerData = current_pair.layerInfo;
        MyTask& current_task = current_pair.task;

        std::unordered_set<int> processed_pixels;

        // int prev_layer_id = layerData.id - 1;

        for (const auto& prev_pair : layer_task_correspondences) {
            const LayerData& prev_layerData = prev_pair.layerInfo;
            const MyTask& prev_task = prev_pair.task;

            int num_pixels_in_prev_layer = 0;
            // if (prev_layerData.id != prev_layer_id) continue;

            // if (prev_layerData.layer->name != layerData.layer->bottom->name) continue;
            // std::cout << "Found previous layer ID: " << prev_layer_id << " (task ID: " << prev_layerData.task_id << ")\n";

            // std::cout << "Processing layer ID: " << layerData.id 
            //           << " (task ID: " << current_task.get_id() 
            //           << ", name: " << layerData.layer->name << ")\n";
                      
            if (!layerData.layer->bottom) continue;

            // std::cout << "Comparing: prev='" << prev_layerData.layer->name
            //         << "' vs bottom='" << layerData.layer->bottom->name << "'\n";

            if (prev_layerData.layer->name != layerData.layer->bottom->name) continue;

            // std::cout << "----------Found matching bottom" << std::endl; 
            std::unordered_set<int> prev_layer_operations;
            for (const auto& [prev_node_id, node_info_prev] : prev_layerData.node_map) {
                for (int op_index : node_info_prev.operation_indices) {
                    prev_layer_operations.insert(op_index);
                }
            }
            for (const auto& [node_id, node_info] : layerData.node_map) {
                for (int pixel : node_info.pixels) {
                    if (processed_pixels.count(pixel)) continue;

                    if (prev_layer_operations.count(pixel)) {
                        processed_pixels.insert(pixel);
                        // std::cout << "  Match: pixel " << pixel << " found in previous layer operations.\n";
                        num_pixels_in_prev_layer++;

                        if (layerData.predecessors.insert(prev_layerData.task_id).second) {
                            // std::cout << "  Adding predecessor: Task " << prev_layerData.task_id << " → Task " << layerData.task_id << "\n";
                            current_task.add_predecessor(prev_task.get_id());
                        }
                    }
                }
            }
            current_task.set_cost(prev_layerData.task_id, num_pixels_in_prev_layer);
        }
    }

    // std::cout << "=== Task Creation Details ===\n";
    // for (auto& current_pair : layer_task_correspondences) {
    //     std::cout << "Layer name: " << current_pair.layerInfo.layer->name
    //             //   << ", Layer ID: " << current_pair.layerInfo.id 
    //             //   << ", Task ID: " << current_pair.task.get_id() 
    //             //   << ", Predecessors: ";
    //               << ", Task ID: " << current_pair.task.get_id()
    //               << ", Layer ID: " << current_pair.layerInfo.layer->type
    //               << ", WCET: " << current_pair.task.get_wcet()
    //               << ", Operations: " << current_pair.layerInfo.node_map.size()
    //             //   << ", Input Size: " << task.get_input_size() 
    //             //   << ", Output Size: " << task.get_output_size() 
    //               << ", Predecessors: ";
    //     for (int pred : current_pair.task.get_predecessors()) {
    //         std::cout << pred << " ";
    //         std::cout << " (cost: " << current_pair.task.get_cost(pred) << "); ";

    //     }
    //     std::cout << "\n";
    // }
    // std::cout << "===========================\n\n";

    std::vector<MyTask> final_tasks;
    for (auto& current_pair : layer_task_correspondences) {
        final_tasks.push_back(current_pair.task);
    }
        
    return std::make_tuple(final_tasks, layer_task_correspondences);
}