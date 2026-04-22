#################################################################################################
cmake_minimum_required(VERSION 3.10)

project(CNN_analysis)

# enable_testing()

set(SYSTEM x86-64_linux)
set(LIBFORMAT static_pic)
set(CMAKE_CXX_STANDARD 20)
set(CATCH2_TEST_OUTPUT "console")

# Find zlib package
find_package(ZLIB REQUIRED)

# --- Include paths ---
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/../lib/inc
    ${CMAKE_CURRENT_SOURCE_DIR}/inc
    ${CMAKE_CURRENT_SOURCE_DIR}/../sched_analyzer/src
)

# --- Main source files (non-test) ---
# All source files except the main application
set(LIB_SOURCES
    src/node.cpp
    src/node_creation.cpp
    ../lib/src/parson.c
    ../lib/src/tools.c
    ../lib/src/conv.c
    src/platform.cpp
    src/translator.cpp
    src/conv_metrics.cpp
    src/pool_metrics.cpp
    src/fc_metrics.cpp
    model/MNIST/read_mnist.cpp
    src/atomic_operation_count.cpp
    src/output_creator.cpp
    ../sched_analyzer/src/task/task.cpp
    ../sched_analyzer/src/task/exceptions.cpp
    ../sched_analyzer/src/tgraph/has_predecessor.cpp
    ../sched_analyzer/src/aer/dag_aer.cpp
    ../sched_analyzer/src/edf/dbf_list.cpp
    ../sched_analyzer/src/aer/tg_dot.cpp
    ../sched_analyzer/src/ast/ast_element.cpp
    ../sched_analyzer/src/parser/ast_json.cpp
    ../sched_analyzer/src/fixedpriority/rbf_list.cpp
    heuristic/src/variables.cpp
    heuristic/src/heuristic.cpp
    heuristic/src/partitioning.cpp
    heuristic/src/task_creating.cpp
)

# Main application source (with main())
set(MAIN_SOURCES
    tests/scheduler_deadline.cpp
    # tests/scheduler.cpp
)

# --- Main executable (non-test app, if any) ---
add_executable(main ${MAIN_SOURCES} ${LIB_SOURCES})
target_link_libraries(main yaml-cpp ${ZLIB_LIBRARIES})

# ========================
# Catch2 Unit Test Section
# ========================
# --- Download and link Catch2 via FetchContent ---
include(FetchContent)
FetchContent_Declare(
  Catch2
  GIT_REPOSITORY https://github.com/catchorg/Catch2.git
  GIT_TAG v3.5.3 # or latest stable
)
FetchContent_MakeAvailable(Catch2)

# --- Test executable ---
add_executable(tests
    tests/unit_tests/test_task_creation.cpp
    tests/unit_tests/test_tasksCNN.cpp
    ${LIB_SOURCES}  # <-- this includes tools.c and others
)

target_link_libraries(tests
    Catch2::Catch2WithMain
    yaml-cpp
    ${ZLIB_LIBRARIES}
)

target_include_directories(tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../lib/inc
    ${CMAKE_CURRENT_SOURCE_DIR}/inc
    ${CMAKE_CURRENT_SOURCE_DIR}/../sched_analyzer/src
)

# target_sources(tests PRIVATE ${SOURCE_FILES})

# --- CTest integration ---
include(CTest)
include(Catch)
catch_discover_tests(tests)

# #################################################################################################
# cmake_minimum_required(VERSION 3.10)

# project(CNN_analysis)

# # cmake -DUSE_MERGE_MAIN=ON ..
# # cmake -DUSE_MERGE_MAIN=OFF ..
# # option(USE_MERGE_MAIN "Use main with merge functionality" OFF)
# # option(USE_PIXEL_MAIN "Use main with pixel functionality" OFF)

# set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# set(CMAKE_CXX)

# set(SYSTEM x86-64_linux)
# set(LIBFORMAT static_pic)

# # set(CPLEXDIR $ENV{CPLEX_DIR})
# # set(CONCERTDIR $ENV{CONCERT_DIR})

# # Check if the environment variables are set
# if(DEFINED ENV{CPLEX_DIR})
#     set(CPLEXDIR $ENV{CPLEX_DIR})
# else()
#     message(FATAL_ERROR "CPLEX_DIR environment variable is not set")
# endif()

# if(DEFINED ENV{CONCERT_DIR})
#     set(CONCERTDIR $ENV{CONCERT_DIR})
# else()
#     message(FATAL_ERROR "CONCERT_DIR environment variable is not set")
# endif()

# # Print the values to verify
# message(STATUS "CPLEXDIR: ${CPLEXDIR}")
# message(STATUS "CONCERTDIR: ${CONCERTDIR}")

# set(CPLEXINCDIR ${CPLEXDIR}/include)
# set(CONCERTINCDIR ${CONCERTDIR}/include)

# set(CPLEXLIBDIR ${CPLEXDIR}/lib/${SYSTEM}/${LIBFORMAT})
# set(CONCERTLIBDIR ${CONCERTDIR}/lib/${SYSTEM}/${LIBFORMAT})

# add_definitions(-DIL_STD)

# include_directories(${CPLEXINCDIR} ${CONCERTINCDIR})

# link_directories(${CPLEXLIBDIR} ${CONCERTLIBDIR})

# find_library(CPLEX_LIBRARY
#     NAMES cplex
#     HINTS ${CPLEXLIBDIR}
# )

# # Find zlib package
# find_package(ZLIB REQUIRED)

# add_library(cplex UNKNOWN IMPORTED)
# set_property(TARGET cplex PROPERTY IMPORTED_LOCATION "${CPLEX_LIBRARY}")
# # message("cplex configuration file directory: ${CPLEX_LIBRARY}")

# find_library(CONCERT_LIBRARY
#     NAMES concert
#     HINTS ${CONCERTLIBDIR}
# )
# add_library(concert UNKNOWN IMPORTED)
# set_property(TARGET concert PROPERTY IMPORTED_LOCATION "${CONCERT_LIBRARY}")
# # message("concert configuration file directory: ${CONCERT_LIBRARY}")

# find_library(ILOCPLEX_LIBRARY
#     NAMES ilocplex
#     HINTS ${CPLEXLIBDIR}
# ) 
# add_library(ilocplex UNKNOWN IMPORTED)
# set_property(TARGET ilocplex PROPERTY IMPORTED_LOCATION "${ILOCPLEX_LIBRARY}")
# # message("ilocplex configuration file directory: ${ILOCPLEX_LIBRARY}")

# set(CPLEX_LIBS ${CPLEX_LIBRARY} ${CONCERT_LIBRARY} ${ILOCPLEX_LIBRARY})

# include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../lib/inc ${CMAKE_CURRENT_SOURCE_DIR}/inc)

# set(SOURCE_FILES
#     src/node.cpp
#     src/node_creation.cpp
#     ../lib/src/parson.c
#     ../lib/src/tools.c
#     src/platform.cpp
#     src/translator.cpp
#     src/conv_metrics.cpp
#     src/pool_metrics.cpp
#     src/fc_metrics.cpp
#     optimizers/src/variables.cpp
#     optimizers/src/distr_opt_minex.cpp  
#     # optimizers/src/distr_opt_minex_batch.cpp      
#     optimizers/src/global_opt.cpp
#     optimizers/src/distr_opt_interdeadline.cpp
#     optimizers/src/constraints.cpp
#     optimizers/src/constraints_batch.cpp
#     optimizers/src/print.cpp
#     optimizers/src/opt_status.cpp
#     model/MNIST/read_mnist.cpp
#     src/atomic_operation_count.cpp
#     src/output_creator.cpp

#     # Heuristic
#     heuristic/src/variables.cpp
#     heuristic/src/heuristic.cpp
#     heuristic/src/partitioning.cpp

#     # tests/ilps.cpp
#     # tests/optimizers_varying_image_size.cpp
#     # tests/optimizers_varying_density.cpp
#     # tests/optimizers_varying_granularity.cpp
#     # tests/optimizers_tasks_interfereance.cpp

#     # tests/optimizer_heuristic.cpp
#     tests/scheduler.cpp
# )

# add_executable(main ${SOURCE_FILES})
# target_link_libraries(main ${CPLEX_LIBS} ${CPLEX_LIBS})
# target_link_libraries(main yaml-cpp)
# target_link_libraries(main ${ZLIB_LIBRARIES})
