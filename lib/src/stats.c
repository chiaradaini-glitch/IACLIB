
#include <time.h>





struct timespec get_performance_timer(){
    struct timespec start_time;
    clock_gettime(CLOCK_MONOTONIC_RAW, &start_time);
    return start_time;
};

long long get_performance_time_diff_in_ns(struct timespec startTime, struct timespec endTime){
    long long diffInNanos = (endTime.tv_sec - startTime.tv_sec) * (long)1e9 + (endTime.tv_nsec - startTime.tv_nsec);
    return diffInNanos;
}

float get_performance_time_diff_in_float_ms(struct timespec startTime, struct timespec endTime){
    long long diffInNanos = (endTime.tv_sec - startTime.tv_sec) * (long)1e9 + (endTime.tv_nsec - startTime.tv_nsec);
    float diffInMs = diffInNanos/1000000.f;
    return diffInMs;
}

long timer_end(struct timespec start_time){
    struct timespec end_time;
    clock_gettime(CLOCK_MONOTONIC_RAW, &end_time);
    // clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &end_time);
    long diffInNanos = (end_time.tv_sec - start_time.tv_sec) * (long)1e9 + (end_time.tv_nsec - start_time.tv_nsec);
    return diffInNanos;
}

