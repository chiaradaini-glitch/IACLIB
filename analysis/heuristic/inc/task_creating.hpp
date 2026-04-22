#ifndef TASK_CREATING_HPP
#define TASK_CREATING_HPP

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
#include "partitioning.hpp"
#include <task/task_models.hpp>
#include <task/has_processor.hpp>
#include <edf/dbf_analysis.hpp>

#include <tgraph/task_graph.hpp>
#include <tgraph/prec_encoding.hpp>

#include <task/task.hpp>
#include <task/exceptions.hpp>

#include <aer/has_spcore.hpp>
#include <aer/dag_aer.hpp>

using namespace std;
using namespace Scan;

using MyTask = TaskEx<Task, HasOffset, HasProperty<int>, HasSPCore, HasPredecessor>;

struct LayerTaskCorrespondence {
    LayerData layerInfo;
    MyTask task;
};

std::tuple<std::vector<MyTask>, std::vector<LayerTaskCorrespondence>> convertPartitionsToTasks(CNN *cnn, std::vector<Partition>& partitions, int deadline, int period);

#endif