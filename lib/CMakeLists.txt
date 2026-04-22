
##########################################################################################
# options

option(DEBUG                        "Enable debugging" ON)

option (IACLIB_WITH_GTEST           "Build with the use of google test framework." ON)
option (IACLIB_WITH_CUDA            "Build IACLIB with CUDA enable." OFF)
option (IACLIB_WITH_SIMPLE_TESTS    "Build IACLIB with simple tests/demos executables." OFF)




# CAUTION! Turn off debugging when benchmarks run are planned
if(DEBUG)
    message("CAUTION! DEBUG mode ON! Turn off debugging when benchmarks run are planned")
endif(DEBUG)







##########################################################################################
# IACLIB common part
cmake_minimum_required(VERSION 3.16 )
project(IACLIB)
link_directories("/usr/lib/x86_64-linux-gnu/")
include_directories("/usr/include")
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/inc)
set(IACLIB_SRC 
    src/tools.c
    src/stats.c
    src/conv.c
    src/fc.c
    src/pooling.c
    src/inference.c
    src/activation.c
    src/parson.c
)
# add_library(iaclib SHARED ${IACLIB_SRC})
# add_library(iaclib_static STATIC ${IACLIB_SRC})

# this is the "object library" target: compiles the sources only once
add_library(objlib OBJECT ${IACLIB_SRC})

# shared libraries need PIC
set_property(TARGET objlib PROPERTY POSITION_INDEPENDENT_CODE 1)

# shared and static libraries built from the same object files
add_library(iaclib SHARED $<TARGET_OBJECTS:objlib>)
# target_compile_definitions(iaclib PRIVATE -DDEBUG -DIACLIB_WITH_GTEST -DIACLIB_WITH_CUDA)

add_library(iaclib_static STATIC $<TARGET_OBJECTS:objlib>)
# target_compile_definitions(iaclib_static PRIVATE -DDEBUG -DIACLIB_WITH_GTEST -DIACLIB_WITH_CUDA)


file(COPY model DESTINATION .)

add_library(test_tools STATIC tests/test_tools.cpp)

##########################################################################################
# All tests with gtest framework
if (IACLIB_WITH_GTEST)
    message("IACLIB_WITH_GTEST is ON")
    find_package(Threads REQUIRED)
    set(GTEST_DIR googletest)

    # set(SOURCE_FILES
    # tests/mnist_dataset/test_mnist.cpp
    # tests/mnist_dataset/read_mnist.cpp
    # # tests/test.cpp

    set(CPU_GTEST_SRC_FILES
        # tests/test_tools.cpp
        tests/test_main.cpp
    )
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/inc ${GTEST_DIR}/include)
    link_directories(${GTEST_DIR}/lib)

    add_executable(gtest_iaclib)
    target_sources(gtest_iaclib PRIVATE ${CPU_GTEST_SRC_FILES})
    target_link_libraries(gtest_iaclib m gtest  Threads::Threads gtest_main iaclib_static test_tools)


    # target_compile_definitions(gtest_iaclib PRIVATE -DDEBUG -DIACLIB_WITH_GTEST -DIACLIB_WITH_CUDA)

endif (IACLIB_WITH_GTEST)


##########################################################################################
#  IA CUDA lib
if (IACLIB_WITH_CUDA)
    message("IACLIB_WITH_CUDA is ON")
#    add_compile_options(-ftrack-macro-expansion=0)
#    add_compile_options(-fno-diagnostics-show-caret)
    set (CMAKE_CUDA_ARCHITECTURES 60 70 80 90)
    set(CUDA_NVCC_FLAGS	-gencode arch=compute_20,code=sm_20
            -gencode arch=compute_30,code=sm_30 -gencode arch=compute_35,code=sm_35
            -gencode arch=compute_37,code=sm_37 -gencode arch=compute_50,code=sm_50
            -gencode arch=compute_50,code=compute_50
    )
    find_package(CUDA REQUIRED)
    enable_language(CUDA)
    include_directories("${CUDA_INCLUDE_DIRS}")
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/inc ${CMAKE_CURRENT_SOURCE_DIR}/inc/cuda)
    include_directories(${CMAKE_CURRENT_SOURCE_DIR})

    set(IACLIB_CUDA_SRC
        src/cuda/tools.cu
        src/cuda/conv2d.cu
        src/cuda/pooling.cu
        src/cuda/fc.cu
        src/cuda/inference.cu
    )

    # target_link_libraries(cuTest m iaclib iacudalib)
    # add_library(iacudalib SHARED ${IACLIB_CUDA_SRC})
    # add_library(iacudalib_static STATIC ${IACLIB_CUDA_SRC})
    
    # add_library(cuobjlib OBJECT ${IACLIB_CUDA_SRC})
    add_library(cuobjlib OBJECT ${IACLIB_SRC} ${IACLIB_CUDA_SRC})
    target_compile_definitions(cuobjlib PRIVATE -DDEBUG -DIACLIB_WITH_GTEST -DIACLIB_WITH_CUDA)

    # shared libraries need PIC
    set_property(TARGET cuobjlib PROPERTY POSITION_INDEPENDENT_CODE 1)
    
    # shared and static libraries built from the same object files
    add_library(iacudalib SHARED $<TARGET_OBJECTS:cuobjlib>)
    target_compile_definitions(iacudalib PRIVATE -DDEBUG -DIACLIB_WITH_GTEST -DIACLIB_WITH_CUDA)

    add_library(iacudalib_static STATIC $<TARGET_OBJECTS:cuobjlib>)
    target_compile_definitions(iacudalib_static PRIVATE -DDEBUG -DIACLIB_WITH_GTEST -DIACLIB_WITH_CUDA)
    
    ##############################################################
    # CU TESTS
    set(GPU_TEST_SRC_FILES
        src/stats.c
        # tests/test_tools.cpp
        tests/cuTest.cpp
    )


    # add PTX output
    # add_library(CudaPTX OBJECT src/cuda/conv2d.cu)
    # set_property(TARGET CudaPTX PROPERTY CUDA_PTX_COMPILATION ON)

    # install(TARGETS CudaPTX
    #    OBJECTS DESTINATION bin/ptx 
    # )

    add_executable(cuTest)
    target_sources(cuTest PRIVATE ${GPU_TEST_SRC_FILES})

    # target_link_libraries(cuTest m iaclib_static iacudalib_static test_tools)
    target_link_libraries(cuTest m iacudalib_static test_tools)
    target_compile_definitions(cuTest PRIVATE -DDEBUG -DIACLIB_WITH_GTEST -DIACLIB_WITH_CUDA)



    ##############################################################
    # CU BENCHMARKS
    set(GPU_BENCH_SRC_FILES
        src/stats.c
        # tests/test_tools.cpp
        tests/cuBenchmarks.cpp
    )

    add_executable(cuBench)
    target_sources(cuBench PRIVATE ${GPU_BENCH_SRC_FILES})

    target_link_libraries(cuBench m iacudalib_static test_tools)
    target_compile_definitions(cuBench PRIVATE -DDEBUG -DIACLIB_WITH_GTEST -DIACLIB_WITH_CUDA)
    

    ##############################################################
    # CU EXAMPLE
    set(GPU_EXAMPLE_SRC_FILES
        tests/cuInference_example.cpp
    )

    add_executable(cuInference_example)
    target_sources(cuInference_example PRIVATE ${GPU_EXAMPLE_SRC_FILES})

    target_link_libraries(cuInference_example m iacudalib_static)
    target_compile_definitions(cuInference_example PRIVATE -DDEBUG -DIACLIB_WITH_CUDA)

endif (IACLIB_WITH_CUDA)

##########################################################################################
# simple tests execs for demos
if (IACLIB_WITH_SIMPLE_TESTS)
    message("IACLIB_WITH_SIMPLE_TESTS is ON")

    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/inc)

    add_executable(simple_test_conv tests/simple_test_conv.cpp)
    target_link_libraries(simple_test_conv iaclib_static test_tools)
    target_compile_definitions (cuTest PRIVATE -DDEBUG -DIACLIB_WITH_GTEST -DIACLIB_WITH_CUDA)

endif (IACLIB_WITH_SIMPLE_TESTS)



