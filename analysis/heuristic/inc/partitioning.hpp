#ifndef PARTITIONING_HPP
#define PARTITIONING_HPP

#include "variables.hpp"
#include "../inc/node.hpp"
#include "../inc/node_creation.hpp"
#include "../inc/translator.hpp"
#include "../inc/platform.hpp"
#include "data.h"
#include "tools.h"
#include "../inc/opt_status.hpp"
#include <unordered_map>
#include <sstream>

// #include <task/task_models.hpp>
// #include <task/has_processor.hpp>
// #include <edf/dbf_analysis.hpp>

#include <tgraph/task_graph.hpp>
#include <tgraph/prec_encoding.hpp>

#include <task/task.hpp>
#include <task/exceptions.hpp>
#include <aer/has_spcore.hpp>
#include <task/has_property.hpp>

using namespace std;
using namespace Scan;

using MyTask = TaskEx<Task, HasOffset, HasProperty<int>, HasSPCore, HasPredecessor>;

struct Pixels {
    int first_pixel = -1;  // Default invalid value
    int last_pixel = -1;  // Default invalid value

    // Method to update the min and max pixels
    void update(int pixel) {
        if (first_pixel == -1 || pixel < first_pixel) {
            first_pixel = pixel;
        }
        if (last_pixel == -1 || pixel > last_pixel) {
            last_pixel = pixel;
        }
    }
};

struct LayerData {
    int id;
    Layer *layer;
    nodeDataMap node_map;
    int task_id;
    std::unordered_set<int> predecessors;
    bool first_cut = false;  // Flag to indicate if it's the first cut
    bool is_fc = false;  // Flag to indicate if it's a fully connected layer
    // Members to store first and last pixel
    int first_pixel = -1;  // Default invalid value
    int last_pixel = -1;   // Default invalid value

    void add_predecessor_layer(int predecessor_task_id) {
        predecessors.insert(predecessor_task_id);
    }

    int getWCET() {
        int WCET = 0;
        for (auto& node : node_map) {
            WCET += node.second.computationTime;
        }
    return WCET; 
    }
    
    // Method to find and update the min/max pixels
    void findAndUpdatePixels() {
        Pixels pixels;

        // Iterate over node_map to find the smallest and largest pixel
        for (const auto& entry : node_map) {
            const auto& node_info = entry.second;

            // If the node's pixels set is not empty, find the smallest and largest pixel
            if (!node_info.pixels.empty()) {
                for (int pixel : node_info.pixels) {
                    pixels.update(pixel);  // Update min/max pixel using the Pixels struct
                }
            }
        }

        // Set the first and last pixels in LayerData
        first_pixel = pixels.first_pixel;
        last_pixel = pixels.last_pixel;
    }
};


struct Partition {
    int index;
    std::vector<LayerData> layers;
};

int findFirstFCLayer(CNN* cnn);
std::pair<int, int> countLayers(CNN* cnn);
void printPartitions(const std::vector<Partition>& partitions);
std::vector<Partition> horizontalPartitioning(std::vector<VariablesHiddenLayers>& variablesLayersVec, DATA3D* image, std::vector<Partition> verticalPartitions, const int numHorPartitions, const PlatformParameters& params);
void resetLayerMatrices(VariablesHiddenLayers& layerVars, int numCores);
std::vector<Partition> verticalPartitioning(std::vector<VariablesHiddenLayers>& variablesLayersVec, int numVerPartitions, int numCores, const PlatformParameters& params);
std::vector<Partition> firstPartitioning(CNN *cnn, DATA3D* image, PlatformParameters& params);
std::vector<Partition> generalPartitioning(CNN *cnn, DATA3D* image, PlatformParameters& params, int numVerPartitions, int numHorPartitions);

#endif