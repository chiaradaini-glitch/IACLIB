#ifndef OUTPUT_CREATOR_HPP
#define OUTPUT_CREATOR_HPP

#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>
using json = nlohmann::json;
#include "opt_status.hpp"
#include "../heuristic/inc/variables.hpp"
#include <type_traits>
#include "../heuristic/inc/task_creating.hpp"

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

using namespace std;
using namespace Scan;

using MyTask = TaskEx<Task, HasOffset, HasProperty<int>, HasSPCore, HasPredecessor>;
// using DAG_AER = TaskGraph<MyTask>;

void writeJSON(const OptimisationResult &result, const std::string &fileName, PlatformParameters& params);
void createJSON(AER::DAG_AER dag, std::tuple<std::vector<MyTask>, std::vector<LayerTaskCorrespondence>> tasksTuple, const std::string &fileName);

#endif