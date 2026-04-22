#ifndef IACLIB_TOOLS_CUH__
#define IACLIB_TOOLS_CUH__

#include <stdio.h>
#include <cuda_runtime.h>
#include "config.cuh"
#include "../inc/tools.h"


//////////////////////////////////////////////////////////////////////////////////
// cuda kernel tool funcs def
__global__ void cuSoftmax(DATA_TYPE* ioData, const int size);


//////////////////////////////////////////////////////////////////////////////////
// other cuda tool funcs
#define CuErrChk(cudaCall) { cuAssert((cudaCall), __FILE__, __LINE__); }

DATA_TYPE* cuGetPreviousLayerOutputPtr(Layer* currentLayer);
int cuGetPreviousLayerOutputShape3D(Shape3D* shape /*out*/, const Layer* currentLayer);

// TODO merge into one less layer-type-specific func
// Helpers func used to auto-set cuda threads and blocks config 

int cuPlanCudaGridBlockDims_auto(CuBlockGridParams* p /*out*/, int* realPlannedComputationSize /*out*/, const Shape3D* outputShape /*in*/);
int cuPlanCudaGridBlockDim_flat(CuBlockGridParams* p /*out*/, const Shape3D* outputShape, const int blockDim_x, const int targetBlockSize);
// For benchmarck only! Set "blockDim_x" threads per "n_blocks" blocks
int cuPlanCudaGridBlockDim_n_block(CuBlockGridParams* p /*out*/, const Shape3D* outputShape, const int blockDim_x, const int n_blocks);

int cuUpdateDeviceData(DATA3D* deviceDest, DATA3D* hostSrc, int destOffset);
int cuGetDeviceData(DATA3D* hostDest, DATA3D* deviceSrc);



inline void cuAssert(cudaError_t code, const char *file, int line, bool abort=true) {
   if (code != cudaSuccess) {
      fprintf(stderr,"CUDAassert: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}


// cuda reset device 
int cuReset();



#endif