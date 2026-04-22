#include "../inc/output_creator.hpp"

BoolMatrix translateCtoU(BoolMatrix &c, int pixels, int coalescedBlockSize) {
    BoolMatrix u(c.size(), std::vector<bool>(pixels, false)); // Initialize u as a 2D matrix with false

    for (size_t core = 0; core < c.size(); ++core) {
        for (size_t block = 0; block < c[core].size(); ++block) {
            if (c[core][block]) { // Check if this block is '1'
                size_t start = block * coalescedBlockSize;
                size_t end = std::min(start + coalescedBlockSize, static_cast<size_t>(pixels));

                // Mark the corresponding range in u as '1'
                for (size_t i = start; i < end; ++i) {
                    u[core][i] = true;
                }
            }
        }
    }

    return u;
}

Bool3DMatrix translateCtoU3D(Bool3DMatrix &c_3D, int pixels, int coalescedBlockSize) {
    // Initialize u_3D with false values
    Bool3DMatrix u_3D(c_3D.size(), BoolMatrix(c_3D[0].size(), std::vector<bool>(pixels, false)));

    for (size_t srcCore = 0; srcCore < c_3D.size(); ++srcCore) {
        for (size_t dstCore = 0; dstCore < c_3D[srcCore].size(); ++dstCore) {
            for (size_t block = 0; block < c_3D[srcCore][dstCore].size(); ++block) {
                if (c_3D[srcCore][dstCore][block]) { // Check if this block is '1'
                    size_t start = block * coalescedBlockSize;
                    size_t end = std::min(start + coalescedBlockSize, static_cast<size_t>(pixels));

                    // Mark the corresponding range in u_3D[srcCore][dstCore] as '1'
                    for (size_t i = start; i < end; ++i) {
                        u_3D[srcCore][dstCore][i] = true;
                    }
                }
            }
        }
    }

    return u_3D;
}

void writeJSON(const OptimisationResult &result, const std::string &fileName, PlatformParameters& params) {
    json output;

    for (size_t layerIdx = 0; layerIdx < result.variablesLayersVec.size(); ++layerIdx) {
        const auto &layerVars = result.variablesLayersVec[layerIdx];
        json layerTable;
        layerTable["layer_index"] = static_cast<int>(layerIdx);
        // if (!layerVars.layer) {
        //     std::cerr << "Error: Layer pointer is null at layer index " << layerIdx << std::endl;
        //     continue; // Skip this layer
        // }
        layerTable["name"] = layerVars.layer->name;

        json mergesArray;
        json blocksArray;

        // print2DVariable(layerVars.a, "a");
        // print2DVariable(layerVars.c, "c");

        int pixels = 0;
        if (layerVars.is3D){
            pixels = layerVars.u_3D[0][0].size();
            Bool3DMatrix cCopy = layerVars.c_3D;
            Bool3DMatrix u_3D = translateCtoU3D(cCopy, pixels, params.coalesed_block);
        } else {
            pixels = layerVars.u[0].size();
            BoolMatrix cCopy = layerVars.c;
            BoolMatrix u = translateCtoU(cCopy, pixels, params.coalesed_block);
        }

        // Group consecutive `1`s in `a` for tasks (mergesArray)
        for (size_t core = 0; core < layerVars.a.size(); ++core) {
            const auto &coreAssignments = layerVars.a[core]; // Access the inner vector for the core
            bool inTask = false;
            json currentTask;

            for (size_t node = 0; node < coreAssignments.size(); ++node) {
                if (coreAssignments[node] == 1) {
                    if (!inTask) {
                        inTask = true;
                        currentTask = json{};
                        currentTask["core"] = static_cast<int>(core);
                        currentTask["nodes"] = json::array();
                    }
                    currentTask["nodes"].push_back(static_cast<int>(node));
                } else if (inTask) {
                    mergesArray.push_back(currentTask);
                    inTask = false;
                }
            }

            // Handle the last task if it ends at the end of the vector
            if (inTask) {
                mergesArray.push_back(currentTask);
            }
        }

        if (layerVars.is3D) {
            // Handle 3D case for u_3D
            for (size_t srcCore = 0; srcCore < layerVars.u_3D.size(); ++srcCore) {
                for (size_t dstCore = 0; dstCore < layerVars.u_3D[srcCore].size(); ++dstCore) {
                    const auto &pixelAssignments = layerVars.u_3D[srcCore][dstCore]; // Access the pixel-level assignments
                    bool inBlock = false;
                    json currentBlock;

                    for (size_t pixel = 0; pixel < pixelAssignments.size(); ++pixel) {
                        if (pixelAssignments[pixel]) { // Check if pixel is assigned (true)
                            if (!inBlock) {
                                inBlock = true;
                                currentBlock = json{};
                                currentBlock["src_core"] = static_cast<int>(srcCore); // Source core
                                currentBlock["dst_core"] = static_cast<int>(dstCore); // Destination core
                                currentBlock["pixels"] = json::array();
                            }
                            currentBlock["pixels"].push_back(static_cast<int>(pixel));
                        } else if (inBlock) {
                            blocksArray.push_back(currentBlock);
                            inBlock = false;
                        }
                    }

                    // Handle the last block if it ends at the end of the vector
                    if (inBlock) {
                        blocksArray.push_back(currentBlock);
                    }
                }
            }
        } else {
            // Handle 2D case for u
            for (size_t core = 0; core < layerVars.u.size(); ++core) {
                const auto &pixelAssignments = layerVars.u[core]; // Access the pixel-level assignments for the core
                bool inBlock = false;
                json currentBlock;

                for (size_t pixel = 0; pixel < pixelAssignments.size(); ++pixel) {
                    if (pixelAssignments[pixel]) { // Check if pixel is assigned (true)
                        if (!inBlock) {
                            inBlock = true;
                            currentBlock = json{};
                            currentBlock["core"] = static_cast<int>(core);
                            currentBlock["pixels"] = json::array();
                        }
                        currentBlock["pixels"].push_back(static_cast<int>(pixel));
                    } else if (inBlock) {
                        blocksArray.push_back(currentBlock);
                        inBlock = false;
                    }
                }

                // Handle the last block if it ends at the end of the vector
                if (inBlock) {
                    blocksArray.push_back(currentBlock);
                }
            }
        }

        layerTable["merges"] = mergesArray;
        layerTable["blocks"] = blocksArray;
        output["layers"].push_back(layerTable);
    }

    // Write the JSON to a file
    std::ofstream file(fileName);
    if (file.is_open()) {
        file << output.dump(4); // Pretty print with indentation of 4 spaces
        file.close();
        std::cout << "JSON file written successfully to " << fileName << std::endl;
    } else {
        std::cerr << "Error opening file: " << fileName << std::endl;
    }
}

void createJSON(AER::DAG_AER dag, std::tuple<std::vector<MyTask>, std::vector<LayerTaskCorrespondence>> tasksTuple, const std::string &fileName) {
    json output;

    std::vector<LayerTaskCorrespondence> layer_task_correspondences = std::get<1>(tasksTuple);

    output["tasks"] = json::array();

    for (auto it = dag.begin(); it != dag.end(); ++it) {
        const auto& task = *it;
        json task_json;

        task_json["id"] = task.get_id();
        task_json["wcet"] = task.get_wcet();
        task_json["deadline"] = task.get_dline();
        task_json["period"] = task.get_period();

        if constexpr (std::is_base_of_v<HasOffset, MyTask>) {
            task_json["offset"] = task.get_offset();
        }

        if constexpr (std::is_base_of_v<HasSPCore, MyTask>) {
            task_json["core"] = task.get_proc();
        }

        if constexpr (std::is_base_of_v<HasPredecessor, MyTask>) {
            task_json["predecessors"] = task.get_predecessors();
        }

        auto i = std::distance(dag.begin(), it);
        if (i < layer_task_correspondences.size()) {
            auto& correspondence = layer_task_correspondences[i];
            int layer_type = 3; // Default type if not set

            if (correspondence.layerInfo.layer) {
                layer_type = correspondence.layerInfo.layer->type;
                correspondence.layerInfo.findAndUpdatePixels(); // Update the first and last pixel
                task_json["first_pixel"] = correspondence.layerInfo.first_pixel;
                task_json["last_pixel"] = correspondence.layerInfo.last_pixel;
                task_json["input_size"] = task.get_input_size();
                task_json["output_size"] = task.get_output_size();
            }

            task_json["layer_type"] = layer_type;
            task_json["layer_name"] = correspondence.layerInfo.layer->name;
        } else {
            task_json["layer_type"] = 3;
            task_json["stack_size"] = task.get_stack_size();
        }

        output["tasks"].push_back(task_json);
    }

    // Write JSON to file
    std::ofstream file(fileName);
    if (file.is_open()) {
        file << output.dump(4); // 4-space indentation
        file.close();
        // std::cout << "JSON file written successfully to " << fileName << std::endl;
    } else {
        std::cerr << "Error opening file: " << fileName << std::endl;
    }
}