#ifndef TOOLS_H
#define TOOLS_H

#include <time.h>
#include <stdbool.h>
#include "data.h"

#ifdef IACLIB_WITH_CUDA
// #warning "IACLIB_WITH_CUDA from tools.h"
// #include "conv2d.cuh"
// #include "pooling.cuh"
// #include "fc.cuh"
#include "../inc/cuda/conv2d.cuh"
#include "../inc/cuda/pooling.cuh"
#include "../inc/cuda/fc.cuh"
#endif

///////////////////////////////////////////////////////////////////////////////////////
// Compile time conf
///////////////////////////////////////////////////////////////////////////////////////



// consts
#define PADDING_VALUE	0.f

// comment out to turn on mallocs and frees debug helpers (see. bellow)
// #define DEBUG_MALLOC_N_FREE


///////////////////////////////////////////////////////////////////////////////////////
#define IACLIB_SUCCESS    0
#define IACLIB_FAIL       -1

#ifdef USE_FLOAT_TYPE
#define LOG_FLOATS(...)         logFloats(__VA_ARGS__)
#define LOG_FLOATS_3D(...)      logFloats3D(__VA_ARGS__)
#define LOG_COMP_2_FLOATS(...)  logComp2Floats(__VA_ARGS__)
#else
#define LOG_FLOATS(...)         logDoubles(__VA_ARGS__)
#define LOG_FLOATS_3D(...)      logDoubles3D(__VA_ARGS__)
#define LOG_COMP_2_FLOATS(...)  logComp2Doubles(__VA_ARGS__)
#endif

#define ANSI_COLOR_RED     "\x1b[31m"
#define ANSI_COLOR_GREEN   "\x1b[32m"
#define ANSI_COLOR_YELLOW  "\x1b[33m"
#define ANSI_COLOR_RESET   "\x1b[0m"

// TODO? add a light logger to log in various files?
#define LOGF(...)   fprintf(stdout, "LOG|"  __VA_ARGS__)
#define LOG(msg)    LOGF("%s\n", msg)
#define WARNF(...)  printf("WRN|"  __VA_ARGS__)
#define WARN(msg)   WARNF("%s\n", msg)
#define ERR(...)    fatal_error(__VA_ARGS__)

#define LOG_PTR(v)  LOGF(#v ": %p\n", v)
#define LOG_INT(v)  LOGF(#v ": %d\n", v)
#define LOG_FLT(v)  LOGF(#v ": %lf\n", v)



#define IACLIB_INIT_DATA3D(buf, w, h, d) { \
    buf.shape.width = w; \
    buf.shape.height = h; \
    buf.shape.depth = d; \
    IACLIB_MALLOC(buf.raw_data, DATA_TYPE, sizeof(DATA_TYPE) * w * h * d); \
}

    // ptr->shape.width = w; \
    // ptr->shape.height = h; \
    // ptr->shape.depth = d; \


#ifndef DEBUG_MALLOC_N_FREE
#define IACLIB_MALLOC(ptr, ptrType, ...)    {ptr = (ptrType*)malloc(__VA_ARGS__);}
#define IACLIB_FREE(ptr)      {free(ptr);ptr=NULL;}
#define LOG_MALLOCATED_PTR()
#else
#define IACLIB_MAX_DEBUG_MALLOCS  256
#define IACLIB_MAX_DEBUG_MALLOCS_INFO_LEN  512

extern int g_malloc_counter;
extern int g_free_counter;
extern void* g_malloc_ptrs[IACLIB_MAX_DEBUG_MALLOCS];
extern char g_malloc_info[IACLIB_MAX_DEBUG_MALLOCS][IACLIB_MAX_DEBUG_MALLOCS_INFO_LEN];


#define IACLIB_MALLOC(ptr, ptrType, ...)  {ptr = (ptrType*)malloc(__VA_ARGS__); \
    char msg[IACLIB_MAX_DEBUG_MALLOCS_INFO_LEN]; \
    if (ptr!=0){ \
        if (g_malloc_counter<IACLIB_MAX_DEBUG_MALLOCS) { \
            sprintf(msg, "malloc %2i @%p: %s fc: %s in %s:%d", g_malloc_counter, ptr, #ptr, __FUNCTION__, __FILE__, __LINE__); \
        } else { \
            sprintf(msg, "IACLIB_MAX_DEBUG_MALLOCS reached. Increase IACLIB_MAX_DEBUG_MALLOCS to debug moar."); \
        } \
        LOG(msg); \
        g_malloc_ptrs[g_malloc_counter] = ptr; \
        g_malloc_info[g_malloc_counter][0]='\0'; \
        /* strncat(g_malloc_info[g_malloc_counter], msg, strlen(msg)); */ \
        strcat(g_malloc_info[g_malloc_counter], msg); \
        g_malloc_counter++; \
    } else { \
        sprintf(msg, "malloc FAILED for %s \t from %s in %s:%d\n", #ptr, __FUNCTION__, __FILE__, __LINE__); \
        ERR(-333, msg); \
    } \
}


#define IACLIB_FREE(ptr)  { \
    char msg[IACLIB_MAX_DEBUG_MALLOCS_INFO_LEN]; \
    if (ptr!=0){ \
        g_free_counter++; \
        for (int i=0;i<g_malloc_counter;++i){ \
            if (g_malloc_ptrs[i]==ptr) {\
                int cnt = sprintf(msg, "free %2i @%p: %s fc: %s in %s:%d", i, ptr, #ptr, __FUNCTION__, __FILE__, __LINE__); \
                sprintf(&msg[cnt]," m/f : %i/%i", g_malloc_counter, g_free_counter); \
                LOG(msg); \
                break; \
            } \
        } \
    } else { \
        sprintf(msg, "trying to free a NULL pointer for %s \t from %s in file %s:%d", #ptr, __FUNCTION__, __FILE__, __LINE__); \
        WARN(msg); \
    } \
    free(ptr); \
    ptr = NULL; \
}
#define LOG_MALLOCATED_PTR()    { \
    LOG("LOG_MALLOCATED_PTR:"); \
    for (int i=0; i<g_malloc_counter; ++i){ \
        LOGF("%i: %p\n", i, g_malloc_ptrs[i]); \
    } \
}
#endif



// #define XSTR(x) STR(x)
// #define STR(x) #x
// #pragma once 
// #pragma message "IACLIB compilation settings:"
// #ifdef USE_FLOAT_TYPE
// #pragma message " - 32b single precision float type."
// #else
// #pragma message " - 64b double precision float type."
// #endif
// #pragma message " - GPU_GRANULARITY set to " XSTR(GPU_GRANULARITY)


typedef enum
{
    CONVOLUTION,
    POINTWISE,
    DEPTHWISE,
    POOLING,
    FC,
    UNKOWN
} LayerType;

typedef enum
{
    RELU,
    SIGMOID,
    SOFTMAX
} Activation;

typedef enum
{
    MAX,
    AVG,
    AVGMAXPOOLING,
    MIN
} PoolingType;

typedef struct
{
    Shape3D shape;
    int padding, stride;
    int values_size;
    WEIGHT_TYPE *values;
    WEIGHT_TYPE *bias;
} CNNKernels;

typedef struct
{
    Shape1D shape;
    int values_size;
    WEIGHT_TYPE *values;
    WEIGHT_TYPE * bias;
} CNNFc;

typedef struct
{
    Shape3D shape;
    int padding, stride;
    PoolingType type;
} CNNPool;

union LayerPars
{
    CNNKernels kernels; // Conv Kernels
    CNNPool pool;       // Pool
    CNNFc fc;           // Fully connected
};

typedef union LayerPars LayerParams;

#ifdef IACLIB_WITH_CUDA
union LayerCuPars {
    CuConvParams    cuConvParams;
    CuPoolParams    cuPoolParams;
    CuFcParams      cuFcParams;
};
typedef union LayerCuPars LayerCudaParams;
#endif


typedef struct Layer
{
    char name[32];
    DATA3D data;
    struct Layer *top;
    struct Layer *bottom;
    LayerType type;
    LayerParams params;
    Activation activation;
#ifdef IACLIB_WITH_CUDA
    // int granularity;
    LayerCudaParams    cudaParams;
#endif
} Layer;



typedef struct
{
    DATA3D in_data;
    DATA1D out_classes;
    Layer *layers;
} CNN;

#ifdef __cplusplus
extern "C" {
#endif

void fatal_error(int errorCode, const char *message);
void print_warning(const char *message);
void logFloats(const float* ftable, const int ftableSize);
void logFloats3D(const float* dtable, const int width, const int height, const int depth);
void logDoubles(const double* dtable, const int dtableSize);
void logDoubles3D(const double* dtable, const int width, const int height, const int depth);

// Houssam: peut etre homogénéiser celle là pour prendre les des parametres similaire
bool initialize_CNNKernels(CNNKernels *kernels, int width, int height, int depth, int stride, int padding);
bool initialize_CNNPool(CNNPool *pool, int width, int height, int stride, int padding, PoolingType poolingType);
bool initialize_CNNFc(CNNFc *fc, int num_output);

int output_size(Layer *layer);

bool initialize_DATA1D(DATA1D *data, int length);
bool initialize_DATA2D(DATA2D *data, int width, int height);
bool initialize_DATA3D(DATA3D *data, int width, int height, int depth);
//bool initialize_layer(Layer *layer);
void free_DATA3D(DATA3D *data);

int CNN_kernels_params_count(CNNKernels kernels, int previous_channel_count);

CNN *read_model(char *filename, int in_h, int in_w, int int_d, int nb_classes);
CNN* read_model_from_json_file(const char* jsonFilePath
    , const int iWidth, const int iHeight, const int iDepth, const int nb_classes);
int free_model(CNN *cnn);


Layer *find_layer(CNN *cnn, const char *layer_name);
void parse_first_column(char *token, char *p1, char *p2);
bool fill_array(int size, char *token, WEIGHT_TYPE *array);
bool read_weights(CNN *cnn, const char *filename);
int read_data3D_from_csv_file(DATA3D* data, const char* filename);
int read_ints_from_csv_file(int* data, int size, const char* filename);
int read_layer_input_shape_from_csv_file(int* shape, int shapeSize, const char* layerName, const char* filename);
int read_layer_data3D_from_csv_file(DATA3D* data, const char* layerName, const char* filename);

bool parse_CNN(const char *filename, CNN *cnn);
bool calculate_check_params(CNN *cnn);

int layer_data_size(Layer *layer);

void display_Shape3D(Shape3D *shape);
void display_FC(CNNFc *fc);
char *layerType_to_str(LayerType type);
LayerType str_to_layerType(char *str);


char *poolingType_to_str(PoolingType type);
PoolingType str_to_poolingType(char *str);

void display_layer(Layer *layer);
void display_cnn(CNN *cnn);
Activation str_to_activationType(char *str);

// profiling little helpers
long timer_end(struct timespec start_time);
struct timespec get_performance_timer();
long long get_performance_time_diff_in_ns(struct timespec startTime, struct timespec endTime);
float get_performance_time_diff_in_float_ms(struct timespec startTime, struct timespec endTime);

#ifdef __cplusplus
}
#endif

#endif