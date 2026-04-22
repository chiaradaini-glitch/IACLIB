#ifndef IACLIB_CONFIG_CUH__
#define IACLIB_CONFIG_CUH__

#include "data.h"

//********************************************************************************
// Consts for targeted GPU CUDA Compute Capability
// TODO: get these from cuda #defines somewhere? 
#define CUKNL_BLOCK_MAX_THREADS_PER_BLOCK		1024
// Const warp size on the targeted GPU arch
#define CUKNL_WARP_SIZE		32 // warp size of 32 threads is pretty common AFAIK


//********************************************************************************
//Custom hard coded targeted block size ("targeted" means here: it will not always be this axact value). Targeted block size "should" be a multiple of warp size
// #define CUKNL_TARGETED_BLOCK_SIZE (CUKNL_WARP_SIZE*2) 
#define CUKNL_TARGETED_BLOCK_SIZE (CUKNL_WARP_SIZE*4) 

#endif