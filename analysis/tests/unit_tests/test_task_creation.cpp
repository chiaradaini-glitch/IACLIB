#include <catch2/catch_test_macros.hpp>

#include <sstream>
#include <fstream>
#include <iostream>
#include <vector>

#include <task/task.hpp>
#include <task/has_offset.hpp>
#include <task/task_utility.hpp>
#include <edf/dbf_analysis.hpp>
#include <partitioned/partition.hpp>
#include <tgraph/partitioning.hpp>
#include <tgraph/prec_encoding.hpp>

#include <../heuristic/inc/task_creating.hpp>
#include <aer/dag_aer.hpp>
#include <aer/has_spcore.hpp>

// using MyTask = TaskEx<Task, HasOffset, HasSPCore, HasPredecessor>;

// using namespace std;
// using namespace Scan;

TEST_CASE("My test case", "[tag]") {
    REQUIRE(1 + 1 == 2);
}