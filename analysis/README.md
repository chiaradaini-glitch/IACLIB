# IACLIB analysis of CNN Optimization

This project implements two different optimization algorithms:

- ILP (Integer Linear Programming) presented in the paper "Optimizing CNN Inference on
   Multicore Scratchpad Architectures". 

- CNN-PAS presented in the paper "Executing Real-Time CNN applications
   on embedded systems with scratchpad memory".

## ILP - Optimizing CNN Inference on Multicore Scratchpad Architectures

1. **Distributed Optimization - Minimizing Execution Time**:
   - This approach minimizes the execution time of the hidden layers while ensuring that the last layer before the fully connected layer respects the global deadline.
  
2. **Global Optimization**:
   - This approach optimizes the entire CNN as a whole, aiming to reduce the overall execution time while ensuring that all deadlines (global and intermediate) are met.

## Prerequisites

Before running the program, ensure that the following dependencies are installed:

- **CPLEX**: we picked CPLEX from IBM to write th implementation for the ILP. So before running any file, ensure you have it installed and link to the library with the CMake file.

## Usage

1. **File Structure**: the file `ilps.cpp` is located in the `analysis/tests` directory. It contains the main function to run the optimization algorithms.

2. **Model and Parameters Setup**:
   - Ensure that the CNN model file (`model_cnn.dat`) is correct.
   
3. **Configure Image Properties**:
   - Adjust the dimensions (`IMAGE_WIDTH`, `IMAGE_HEIGHT`, `IMAGE_DEPTH`) of the input image as needed.

4. **Set Optimization Parameters**:
   - You can modify the timeout setting (`timeoutSeconds`) and density parameter (`DENSITY`) according to your performance requirements.

5. **Run the Program**:
   - Compile and run the program. The output will display the results of each optimization approach, including the execution time and whether the optimization was successful within the given deadlines.

6. **Functions**

- 'distributedOptimisationMinExTime' : Implements the distributed optimization approach to minimize execution time.
- 'globalOptimisation' : Implements the global optimization approach for the entire CNN.

## ILP constraints and variables

- **Variables**: variables declaration can be found in the file `analysis/ILPs/src/variables.cpp`.
   - a[j][k] : binary variable indicating if task j is assigned to core k.
   - u[i][j][k] : binary variable indicating if the pixel i is present on core j and needs to be transferred to core k.
   - c[i][j][k]: binary variable indicating if the coalesced block is present on core j and needs to be transferred to core k.

- **Constraints**: constraints declaration can be found in the file `analysis/ILPs/src/constraints.cpp`.
   - 'createNodeAssignmentConstraints' : Ensures that each task is assigned to exactly one core.
   - 'createPixelAssignmentConstraints' : Verifies where the pixels are stored and if they need to be transferred.
   - 'createCoalescedBlockConstraints' : Ensures that coalesced blocks are transferred together.
   - 'createMemoryConstraints' : Ensures that the memory usage on each core does not exceed its capacity.
   - 'createTimeConstraints' : Ensures that the execution time of each task does not exceed its deadline.
   - 'createObjectiveFunctionCommunications' : Objective function to minimize communication costs.
   - 'createObjectiveFunctionTime' : Objective function to minimize execution time.

## CNN-PAS - Executing Real-Time CNN applications on embedded systems with scratchpad memory
This section implements the methodology CNN-PAS presented in the paper "Executing Real-Time CNN applications on embedded systems with scratchpad memory". It consists of these steps:

1. **Graph Partitioning**:
   - In this phase we partition the nodes of graph G into a set of concurrent threads to be executed sequentially or in parallel on the platform. The result is a graph of threads G for every task τi.

2. **Thread Allocation**:
   - In this phase, the threads are allocated on the cores. We will use a simple allocation heuristic based on worst-fit to maximize the chances of executing the nodes in parallel. If no allocation can be found, we go back to the phase 1 and produce a different partition of the nodes into threads.

3. **Modeling Data Transfer**:
   - In this phase, we further transform the graphs by adding communication nodes between threads allocated on different cores. Communication nodes model data transfer between local memories, and they are performed by the DMA engines. The results will be a new graph G which encompasses threads and communication nodes. 

4. **Encoding Precedence Constraints**:
   - In this phase we assign offsets and intermediate deadlines to threads and communication nodes so to implicitly enforce the precedence between nodes in graph G.

5. **Communication Nodes Allocation**:
   - Here we partition the communication tasks to the two DMA engines, and we check their schedulability. If the allocation is not feasible, we go back to phase 1.

6. **Scheduling Analysis**:
   - In this phase, we check that all the deadlines computed in the previous step are respected when executing the threads on the multicore platform. If the analysis returns false, we go back to Phase 1 to try a different partitioning of the task graph specifications.

## Prerequisites

Most of the functions used in this section are implemented in another library called sched_analizer, by Giuseppe LIpari. You can find it here: [sched_analizer](https://gitlab.cristal.univ-lille.fr/lipari/sched_analyzer). Be sure to clone it and link it to the project with the CMake file.

## Usage

1. **File Structure**: the file `scheduler.cpp` is located in the `analysis/tests` directory. It contains the main function to run the CNN-PAS methodology.

2. **Model and Parameters Setup**:
   - Ensure that the CNN model file (`model_cnn.dat`) is correct.

3. **Configure Image Properties**:
   - Adjust the dimensions (`IMAGE_WIDTH`, `IMAGE_HEIGHT`, `IMAGE_DEPTH`) of the input image as needed.

4. **Set Optimization Parameters**:
   - You can modify the deadline setting (`DEADLINE`) and the period (`PERIOD`) according to your performance requirements.

5. **Run the Program**:
   - Compile and run the program. The output will display the results of the scheduling analysis, including whether the scheduling was successful within the given deadlines.