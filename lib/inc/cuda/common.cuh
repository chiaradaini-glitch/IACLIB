#ifndef IACLIB_COMMON_CUH__
#define IACLIB_COMMON_CUH__

#include "config.cuh"



typedef struct CuBlockGridParams {
	int numBlocks_x;
	int numBlocks_y;
	int numThreadsPerBlock_x;
	int numThreadsPerBlock_y;
	int numThreadsPerBlock_z;
	int granularity; // number of "math" operations per thread
} CuBlockGridParams;



#endif