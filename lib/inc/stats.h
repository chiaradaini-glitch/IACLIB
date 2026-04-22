#ifndef IACLIB_STATS_H
#define IACLIB_STATS_H

#include <time.h>
#include "tools.h"
// #include <data.h>

///////////////////////////////////////////////////////////////////////////////////////
// Compile time conf
///////////////////////////////////////////////////////////////////////////////////////

// comment out to turn on various time profilng outputs
// #define IACLIB_STATS_ACTIVATED


///////////////////////////////////////////////////////////////////////////////////////






#ifdef IACLIB_STATS_ACTIVATED
// #pragma message " - IACLIB_STATS_ACTIVATED"


typedef struct IacLibStat {
    // TODO layer name/type
    float input_cpy_time;
    float computation_time;
    float overall_1run_time;
    float cuda_input_cpy_time;
    float cuda_computation_time;
    float cuda_overall_1run_time;
    int blockDimX;
    int blockDimY;
    int blockDimZ;
    int gridDimX;
    int gridDimY;
    int granularity;
} IacLibStat;




#ifdef __cplusplus
extern "C" {
#endif



// profiling little helpers
long timer_end(struct timespec start_time);
struct timespec get_performance_timer();
long long get_performance_time_diff_in_ns(struct timespec startTime, struct timespec endTime);
float get_performance_time_diff_in_float_ms(struct timespec startTime, struct timespec endTime);

#ifdef __cplusplus
}
#endif


#endif

#endif