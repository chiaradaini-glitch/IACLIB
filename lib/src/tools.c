
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "tools.h"
#include "parson.h"


#ifdef DEBUG_MALLOC_N_FREE
int g_malloc_counter = 0;
int g_free_counter = 0;
void* g_malloc_ptrs[IACLIB_MAX_DEBUG_MALLOCS] = {0}; // not necessary at global scope but it's just to highlight that we want it filled with zeros
char g_malloc_info[IACLIB_MAX_DEBUG_MALLOCS][IACLIB_MAX_DEBUG_MALLOCS_INFO_LEN];
#endif




void fatal_error(int errorCode, const char *message)
{
    fprintf(stderr, "Fatal Error %d : %s\n", errorCode, message);
    exit(EXIT_FAILURE);
}

void print_warning(const char *message)
{
    printf("\x1b[35mWarning: %s\x1b[0m\n", message);
}

void logFloats(const float* ftable, const int ftableSize) {
    for (int i = 0; i < ftableSize; ++i) {
        printf("% 9.4f ", ftable[i]);
    }
    printf("\n");   
}

void logFloats3D(const float* dtable, const int width, const int height, const int depth) {
    float* p = (float*)dtable;
    for (int k = 0; k < depth; ++k) {
        for (int j = 0; j < height; ++j) {
            for (int i = 0; i < width; ++i) {
                // printf("% 9.4f ", dtable[i + j*width + k*(width*height)]);
                printf("% 8.4f ", *p++);
            }
            printf("\n");
        }
        printf("\n");
    }
    // printf("\n");   
}

void logDoubles(const double* dtable, const int dtableSize) {
    for (int i = 0; i < dtableSize; ++i) {
        printf("% 9.4f ", dtable[i]);
    }
    printf("\n");   
}

void logDoubles3D(const double* dtable, const int width, const int height, const int depth) {
    double* p = (double*)dtable;
    for (int k = 0; k < depth; ++k) {
        for (int j = 0; j < height; ++j) {
            for (int i = 0; i < width; ++i) {
                // printf("% 9.4f ", dtable[i + j*width + k*(width*height)]);
                printf("% 9.4f ", *p++);
            }
            printf("\n");
        }
        printf("\n");
    }
    printf("\n");   
}

bool initialize_CNNKernels(CNNKernels *kernels, int width, int height, int depth, int stride, int padding)
{
    kernels->shape.width = width;
    kernels->shape.height = height;
    kernels->shape.depth = depth;
    kernels->stride = stride;
    kernels->padding = padding;
    return true;
}

bool initialize_CNNPool(CNNPool *pool, int width, int height, int stride, int padding, PoolingType poolingType)
{
    pool->shape.width = width;
    pool->shape.height = height;
    pool->stride = stride;
    pool->padding = padding;
    pool->type = poolingType;
    return true;
}

bool initialize_CNNFc(CNNFc *fc, int num_output)
{
    fc->shape.length = num_output;
    return true;
}

bool initialize_DATA3D(DATA3D *data, int width, int height, int depth)
{
    // data->raw_data = (DATA_TYPE *)malloc(sizeof(DATA_TYPE) * height * width * depth);
    IACLIB_MALLOC(data->raw_data, DATA_TYPE, sizeof(DATA_TYPE) * height * width * depth);
    data->shape.width = width;
    data->shape.height = height;
    data->shape.depth = depth;
    
    if (data->raw_data == NULL){
        return false;
    }
    
    return true;
}

void free_DATA3D(DATA3D *data) {
    IACLIB_FREE(data->raw_data);
}

bool initialize_DATA2D(DATA2D *data, int width, int height)
{
    // data->raw_data = (DATA_TYPE *)malloc(sizeof(DATA_TYPE) * height * width);
    IACLIB_MALLOC(data->raw_data, DATA_TYPE, sizeof(DATA_TYPE) * height * width);
    data->shape.width = width;
    data->shape.height = height;
    if (data == NULL) {
        return false;
    }
    return true;
}

bool initialize_DATA1D(DATA1D *data, int length)
{
    // data->raw_data = (DATA_TYPE *)malloc(sizeof(DATA_TYPE) * length);
    IACLIB_MALLOC(data->raw_data, DATA_TYPE, sizeof(DATA_TYPE) * length);
    data->shape.length = length;
    if (data == NULL) {
        return false;
    }
    return true;
}

int output_size(Layer *layer)
{

    // CHIARA : to do??
}

bool parse_CNN(const char *filename, CNN *cnn)
{

    FILE *file = fopen(filename, "r");
    if (file == NULL){
        char msg[1024]; // unsafe
        sprintf(msg, "Failed to open input file: %s", filename);
        fatal_error(-110, msg);
    }

    Layer *last_inserted_layer = NULL;
    char line[256];
    while (fgets(line, sizeof(line), file) != NULL)
    {
        char *token = strtok(line, " \t\n");
        if (token == NULL)
            continue;

        if (strcmp(token, "layer") == 0)
        {
            // Found the start of a new layer
            // Layer *newLayer = (Layer *)malloc(sizeof(Layer));
            Layer *newLayer = NULL;
            IACLIB_MALLOC(newLayer, Layer, sizeof(Layer));
            
            memset(newLayer, 0, sizeof(Layer));
            newLayer->top = NULL;
            newLayer->bottom = NULL;

            int size = 0;
            int stride = 1;
            int padding = 0;
            int outchannels = 1;
            Activation activation = -1;
            PoolingType poolType = -1;
            // Read and parse the layer definition
            while (fgets(line, sizeof(line), file) != NULL)
            {
                token = strtok(line, " \t\n");
                if (token == NULL)
                    continue;

                if (strcmp(token, "name:") == 0)
                {
                    char *ln = strtok(NULL, " \t\n");
                    strncpy(newLayer->name, ln + 1, strlen(ln) - 2);
                    newLayer->name[strlen(ln) - 2] = '\0';
                }
                else if (strcmp(token, "type:") == 0)
                {
                    char type[64];
                    strncpy(type, strtok(NULL, " \t\n"), sizeof(type));
                    newLayer->type = str_to_layerType(type);
                }
                else if (strcmp(token, "activation:") == 0)
                {
                    char activationType[64];
                    strncpy(activationType, strtok(NULL, " \t\n"), sizeof(activationType));
                    newLayer->activation = str_to_activationType(activationType);


                    if (newLayer->activation == -1)
                    {
                        print_warning("Unknown activation type. Setting it to RELU by default.");
                        newLayer->activation = RELU; // Set to RELU activation by default
                    }
                }
                else if (strcmp(token, "bottom:") == 0)
                {
                    // Houssam:  for instance I will write them back to back
                    char bottom[64];
                    strncpy(bottom, strtok(NULL, " \t\n"), sizeof(bottom));
                    // print_warning("This function is not implemented, and will be processed back to back ");
                }
                else if (strcmp(token, "top:") == 0)
                {
                    // Houssam:  for instance I will write them back to back
                    char top[64];
                    strncpy(top, strtok(NULL, " \t\n"), sizeof(top));
                    // print_warning("This function is not implemented, and will be processed back to back ");
                }
                else if (strcmp(token, "num_output:") == 0)
                {
                    outchannels = atoi(strtok(NULL, " \t\n"));
                }
                else if (strcmp(token, "kernel_size:") == 0)
                {
                    size = atoi(strtok(NULL, " \t\n"));
                }
                else if (strcmp(token, "stride:") == 0)
                {
                    stride = atoi(strtok(NULL, " \t\n"));
                }
                else if (strcmp(token, "pad:") == 0)
                {
                    padding = atoi(strtok(NULL, " \t\n"));
                }

                else if (strcmp(token, "pool:") == 0)
                {
                    char poolTypestr[64];
                    char poolTypeValue[64];

                    strncpy(poolTypeValue, strtok(NULL, " \t\n"), sizeof(poolTypeValue));
                    
                    poolType = str_to_poolingType(poolTypeValue);

                    if (poolType == -1)
                    {
                        print_warning("Unknown pooling type. Setting it to MAX by default.");
                        poolType = MAX; // Set to MAX pooling by default
                    }
                }

                else if (strcmp(token, "}") == 0)
                {
                    switch (newLayer->type)
                    {
                    case CONVOLUTION:

                        if (!initialize_CNNKernels(&newLayer->params.kernels, size, size, outchannels, stride, padding))
                        {
                            fatal_error(-44, "can't initialize CNNKernels");
                        }
                        break;

                    case POOLING:
                        if (!initialize_CNNPool(&newLayer->params.pool, size, size, stride, padding, poolType))
                        {
                            fatal_error(-55, "can't initialize CNNPool");
                        }
                        break;

                    case FC:
                        if (!initialize_CNNFc(&newLayer->params.fc, outchannels))
                        {
                            fatal_error(-55, "can't initialize CNNFc");
                        }
                        break;

                    default:
                        break;
                    }

                    if (cnn->layers == NULL) {
                        cnn->layers = newLayer;
                    } else {
                        last_inserted_layer->top = newLayer;
                    }
                    last_inserted_layer = newLayer;
                    break;
                }
            }
        }
    }
    fclose(file);
}


// ar: TODO proper error mgmt
int parse_CNN_from_json_file(const char *jsonFilePath, CNN *cnn) {
    int rc = IACLIB_SUCCESS;

    JSON_Value* root_value = json_parse_file(jsonFilePath);
    if (root_value == NULL) {
        fatal_error(-300, "JSON model file not found.");
        return IACLIB_FAIL;
    }
    JSON_Array *layers;
    JSON_Object *layer;

    if (json_value_get_type(root_value) != JSONObject) {
        fatal_error(-301, "Cannot parse model from JSON file. Check the file format.");
        return IACLIB_FAIL;
    }

    Layer *last_inserted_layer = NULL;

    layers = json_object_dotget_array(json_object(root_value), "network.layers");

    // printf("json_serialize_to_string(layers): %s\n", json_serialize_to_string(layers));

    for (int i = 0; i < json_array_get_count(layers); ++i) {
        layer = json_array_get_object(layers, i);

        const char *nameStr = NULL;
        const char *typeStr = NULL;
        const char *activationTypeStr = NULL;
        const char *bottomStr = NULL;
        const char *topStr = NULL;

        int knlsize = 0;
        int stride = 1;
        int padding = 0;
        int outchannels = 1;
        Activation activation = -1;
        PoolingType poolType = -1;

        // printf("%s\n", json_object_get_string(layer, "name"));
        // printf("%s\n", json_object_get_string(layer, "type"));
        // printf("%s\n", json_object_get_string(layer, "activation"));
        // printf("%s\n", json_object_get_string(layer, "bottom"));
        // printf("%s\n", json_object_get_string(layer, "top"));
        // printf("%i\n", (int)json_object_dotget_number(layer, "param.num_output"));
        // printf("%i\n", (int)json_object_dotget_number(layer, "param.kernel_size"));
        // printf("%i\n", (int)json_object_dotget_number(layer, "param.stride"));
        // printf("%i\n", (int)json_object_dotget_number(layer, "param.pad"));


        // Found the start of a new layer
        // Layer *newLayer = (Layer *)malloc(sizeof(Layer));
        Layer *newLayer = NULL;
        IACLIB_MALLOC(newLayer, Layer, sizeof(Layer));

        memset(newLayer, 0, sizeof(Layer));
        newLayer->top = NULL;
        newLayer->bottom = NULL;

        nameStr = json_object_get_string(layer, "name");
        // printf("name: %s\n", nameStr);
        // strcpy(newLayer->name, nameStr);
        int len = strlen(nameStr);
        if ((len>0) && (len<sizeof(newLayer->name))) {
            newLayer->name[0]='\0';
            strncat(newLayer->name, nameStr, len);
        } else {
            fatal_error(-43, "Check your model descrition file. A layer name is null or too long.");
        }
        
        typeStr = json_object_get_string(layer, "type");
        // printf("type: %s\n", typeStr);
        newLayer->type = str_to_layerType((char*)typeStr);

        activationTypeStr = json_object_get_string(layer, "activation");
        // printf("activationType: %s\n", activationTypeStr);
        newLayer->activation = str_to_activationType((char*)activationTypeStr);

        bottomStr = json_object_get_string(layer, "bottom");
        // printf("bottom: %s\n", bottomStr);

        topStr = json_object_get_string(layer, "top");
        // printf("top: %s\n", topStr);

        outchannels = (int)json_object_dotget_number(layer, "param.num_output");
        knlsize = (int)json_object_dotget_number(layer, "param.kernel_size");
        stride = (int)json_object_dotget_number(layer, "param.stride");
        padding = (int)json_object_dotget_number(layer, "param.pad");


#ifdef IACLIB_WITH_CUDA
        // newLayer->granularity = (int)json_object_dotget_number(layer, "granularity");
        // // set granularity to 1 by default if there is no granularity settings in the json file (or if oddly set to 0)
        // newLayer->granularity += (newLayer->granularity==0);
        // LOG_INT(newLayer->granularity);
#endif
        // printf("outchannels: %i\n", outchannels);
        // printf("knlsize: %i\n", knlsize);
        // printf("stride: %i\n", stride);
        // printf("padding: %i\n", padding);
        // printf("newLayer->type: %i\n", newLayer->type);
        
        switch (newLayer->type) {
            case CONVOLUTION:

            if (!initialize_CNNKernels(&newLayer->params.kernels, knlsize, knlsize, outchannels, stride, padding)) {
                fatal_error(-44, "can't initialize CNNKernels");
            }
#ifdef IACLIB_WITH_CUDA
            newLayer->cudaParams.cuConvParams.cuBlockGridParams.granularity = (int)json_object_dotget_number(layer, "granularity");
            // set granularity to 1 by default if there is no granularity settings in the json file (or if oddly set to 0)
            newLayer->cudaParams.cuConvParams.cuBlockGridParams.granularity += (newLayer->cudaParams.cuConvParams.cuBlockGridParams.granularity==0);
            // LOG_INT(newLayer->cudaParams.cuConvParams.cuBlockGridParams.granularity);

            // LOG_INT(newLayer->cudaParams.cuConvParams.cuBlockGridParams.numBlocks_x);
            // LOG_INT(newLayer->cudaParams.cuConvParams.cuBlockGridParams.numBlocks_y);
            // LOG_INT(newLayer->cudaParams.cuConvParams.cuBlockGridParams.numThreadsPerBlock_x);
            // LOG_INT(newLayer->cudaParams.cuConvParams.cuBlockGridParams.numThreadsPerBlock_y);
            // LOG_INT(newLayer->cudaParams.cuConvParams.cuBlockGridParams.numThreadsPerBlock_z);
            newLayer->cudaParams.cuConvParams.cuBlockGridParams.numBlocks_x = (int)json_object_dotget_number(layer, "force_cuda_threads_conf.numBlocks_x");
            newLayer->cudaParams.cuConvParams.cuBlockGridParams.numBlocks_y = (int)json_object_dotget_number(layer, "force_cuda_threads_conf.numBlocks_y");
            newLayer->cudaParams.cuConvParams.cuBlockGridParams.numThreadsPerBlock_x = (int)json_object_dotget_number(layer, "force_cuda_threads_conf.numThreadsPerBlock_x");
            newLayer->cudaParams.cuConvParams.cuBlockGridParams.numThreadsPerBlock_y = (int)json_object_dotget_number(layer, "force_cuda_threads_conf.numThreadsPerBlock_y");
            newLayer->cudaParams.cuConvParams.cuBlockGridParams.numThreadsPerBlock_z = (int)json_object_dotget_number(layer, "force_cuda_threads_conf.numThreadsPerBlock_z");
            // LOG_INT(newLayer->cudaParams.cuConvParams.cuBlockGridParams.numBlocks_x);
            // LOG_INT(newLayer->cudaParams.cuConvParams.cuBlockGridParams.numBlocks_y);
            // LOG_INT(newLayer->cudaParams.cuConvParams.cuBlockGridParams.numThreadsPerBlock_x);
            // LOG_INT(newLayer->cudaParams.cuConvParams.cuBlockGridParams.numThreadsPerBlock_y);
            // LOG_INT(newLayer->cudaParams.cuConvParams.cuBlockGridParams.numThreadsPerBlock_z);
#endif
            break;

        case POOLING:
            const char* poolTypeStr = json_object_dotget_string(layer, "param.pool");
            // printf("poolType: %s\n", poolTypeStr);
            
            poolType = str_to_poolingType((char*)poolTypeStr);

            if (poolType == -1) {
                print_warning("Unknown pooling type. Setting it to MAX by default.");
                poolType = MAX; // Set to MAX pooling by default
            }

            if (!initialize_CNNPool(&newLayer->params.pool, knlsize, knlsize, stride, padding, poolType)) {
                fatal_error(-55, "can't initialize CNNPool");
            }
#ifdef IACLIB_WITH_CUDA
            newLayer->cudaParams.cuPoolParams.cuBlockGridParams.granularity = (int)json_object_dotget_number(layer, "granularity");
            // set granularity to 1 by default if there is no granularity settings in the json file (or if oddly set to 0)
            newLayer->cudaParams.cuPoolParams.cuBlockGridParams.granularity += (newLayer->cudaParams.cuPoolParams.cuBlockGridParams.granularity==0);

            newLayer->cudaParams.cuPoolParams.cuBlockGridParams.numBlocks_x = (int)json_object_dotget_number(layer, "force_cuda_threads_conf.numBlocks_x");
            newLayer->cudaParams.cuPoolParams.cuBlockGridParams.numBlocks_y = (int)json_object_dotget_number(layer, "force_cuda_threads_conf.numBlocks_y");
            newLayer->cudaParams.cuPoolParams.cuBlockGridParams.numThreadsPerBlock_x = (int)json_object_dotget_number(layer, "force_cuda_threads_conf.numThreadsPerBlock_x");
            newLayer->cudaParams.cuPoolParams.cuBlockGridParams.numThreadsPerBlock_y = (int)json_object_dotget_number(layer, "force_cuda_threads_conf.numThreadsPerBlock_y");
            newLayer->cudaParams.cuPoolParams.cuBlockGridParams.numThreadsPerBlock_z = (int)json_object_dotget_number(layer, "force_cuda_threads_conf.numThreadsPerBlock_z");
#endif
            break;

        case FC:
            if (!initialize_CNNFc(&newLayer->params.fc, outchannels)) {
                fatal_error(-55, "can't initialize CNNFc");
            }
#ifdef IACLIB_WITH_CUDA
            newLayer->cudaParams.cuFcParams.cuBlockGridParams.granularity = (int)json_object_dotget_number(layer, "granularity");
            // set granularity to 1 by default if there is no granularity settings in the json file (or if oddly set to 0)
            newLayer->cudaParams.cuFcParams.cuBlockGridParams.granularity += (newLayer->cudaParams.cuFcParams.cuBlockGridParams.granularity==0);

            newLayer->cudaParams.cuFcParams.cuBlockGridParams.numBlocks_x = (int)json_object_dotget_number(layer, "force_cuda_threads_conf.numBlocks_x");
            newLayer->cudaParams.cuFcParams.cuBlockGridParams.numBlocks_y = (int)json_object_dotget_number(layer, "force_cuda_threads_conf.numBlocks_y");
            newLayer->cudaParams.cuFcParams.cuBlockGridParams.numThreadsPerBlock_x = (int)json_object_dotget_number(layer, "force_cuda_threads_conf.numThreadsPerBlock_x");
            newLayer->cudaParams.cuFcParams.cuBlockGridParams.numThreadsPerBlock_y = (int)json_object_dotget_number(layer, "force_cuda_threads_conf.numThreadsPerBlock_y");
            newLayer->cudaParams.cuFcParams.cuBlockGridParams.numThreadsPerBlock_z = (int)json_object_dotget_number(layer, "force_cuda_threads_conf.numThreadsPerBlock_z");
#endif
            break;

        default:
            break;
        }

        if (cnn->layers == NULL) {
            cnn->layers = newLayer;
        } else {
            last_inserted_layer->top = newLayer;
        }
        last_inserted_layer = newLayer;
    }

    json_value_free(root_value);

    return rc;
}



bool compute_layer_conv_params(Layer *iterator, Shape3D shape)
{
    // LOG_INT(iterator->data.shape.width);
    // LOG_INT(iterator->data.shape.height);
    // LOG_INT(iterator->data.shape.depth);
    // LOG_INT(iterator->params.kernels.shape.depth);
    // LOG_INT(shape.width);
    // LOG_INT(shape.height);
    // LOG_INT(shape.depth);

    iterator->data.shape.depth = iterator->params.kernels.shape.depth;
    iterator->data.shape.width = ((shape.width + 2 * iterator->params.kernels.padding - iterator->params.kernels.shape.width) / iterator->params.kernels.stride) + 1;
    iterator->data.shape.height = ((shape.height + 2 * iterator->params.kernels.padding - iterator->params.kernels.shape.height) / iterator->params.kernels.stride) + 1;
    
    // int weight_size = (iterator->bottom == NULL) ? CNN_kernels_params_count(iterator->params.kernels, 1) : CNN_kernels_params_count(iterator->params.kernels, iterator->bottom->data.shape.depth);
    int weight_size = (iterator->bottom == NULL) ? CNN_kernels_params_count(iterator->params.kernels, shape.depth) : CNN_kernels_params_count(iterator->params.kernels, iterator->bottom->data.shape.depth);
    iterator->params.kernels.values_size = weight_size;
    // LOG_PTR(iterator->bottom);
    // LOG_INT(iterator->params.kernels);
    // LOG_INT(weight_size);

    IACLIB_MALLOC(iterator->params.kernels.values, WEIGHT_TYPE, sizeof(WEIGHT_TYPE) * weight_size);
    if (iterator->params.kernels.values == NULL) {
        return false;
    }

    IACLIB_MALLOC(iterator->params.kernels.bias, WEIGHT_TYPE, sizeof(WEIGHT_TYPE) * iterator->params.kernels.shape.depth);
    if (iterator->params.kernels.bias == NULL) {
        return false;
    }

    return true;
}

bool compute_layer_pool_params(Layer *iterator)
{
    Shape3D shape = iterator->bottom->data.shape;
    iterator->data.shape.depth = iterator->bottom->params.kernels.shape.depth;
    iterator->data.shape.width = floor((shape.width - iterator->params.pool.shape.width + 2 * iterator->params.pool.padding) / iterator->params.pool.stride) + 1;
    iterator->data.shape.height = floor((shape.height - iterator->params.pool.shape.height + 2 * iterator->params.pool.padding) / iterator->params.pool.stride) + 1;
    return true;
}

bool compute_layer_fc_params(Layer *iterator)
{
    int weight_size = iterator->params.fc.shape.length * layer_data_size(iterator->bottom);
    iterator->params.fc.values_size = weight_size;
    // iterator->params.fc.values = (WEIGHT_TYPE *)malloc(sizeof(WEIGHT_TYPE) * weight_size);
    IACLIB_MALLOC(iterator->params.fc.values, WEIGHT_TYPE, sizeof(WEIGHT_TYPE) * weight_size);

    // iterator->params.fc.bias = (WEIGHT_TYPE *)malloc(sizeof(WEIGHT_TYPE) * iterator->params.fc.shape.length);
    IACLIB_MALLOC(iterator->params.fc.bias, WEIGHT_TYPE, sizeof(WEIGHT_TYPE) * iterator->params.fc.shape.length);
    
    iterator->data.shape.width = iterator->params.fc.shape.length;
    iterator->data.shape.height = 1;
    iterator->data.shape.depth = 1;
    return iterator->params.fc.values != NULL && iterator->params.fc.bias != NULL;
}

/*************************************************************************************
 * @brief fill cnn struct with remaining calculations 
 * AND allocate necessary tables : knls matrixes, bias vectors, etc.
 * 
 * @param cnn 
 * @return 
 * 
 * 
*/
bool calculate_check_params(CNN *cnn) {

    // linking bottom and top (not very important regarding the current implemetation)
    Layer* iterator = NULL;
    
    if (cnn->layers->top != NULL) { // more than 1 layer?
        iterator = cnn->layers->top;
        Layer* bottom = cnn->layers;
        iterator->bottom = NULL;
        while (iterator != NULL) {
            iterator->bottom = bottom;
            bottom = bottom->top;
            iterator = iterator->top;
        }
    }
    // Calculating the different sizes
    iterator = cnn->layers;

    // We must calculate the depth and the shape of the output
    Shape3D shape = {cnn->in_data.shape.width, cnn->in_data.shape.height, cnn->in_data.shape.depth};
    compute_layer_conv_params(iterator, shape);
    iterator = iterator->top;
    while (iterator != NULL) {
        switch (iterator->type) {
            case CONVOLUTION:
                compute_layer_conv_params(iterator, iterator->bottom->data.shape);
                break;

            case POOLING:
                compute_layer_pool_params(iterator);
                break;

            case FC:
                compute_layer_fc_params(iterator);
                break;

            default:
                break;
        }

        iterator = iterator->top;
    }
}

CNN *read_model(char *filename, int in_h, int in_w, int in_d, int nb_classes)
{
    // CNN *cnn = (CNN *)malloc(sizeof(CNN));
    CNN *cnn = NULL;
    IACLIB_MALLOC(cnn, CNN, sizeof(CNN));
    
    if (cnn == NULL)
        return NULL;
    cnn->layers = NULL;
    // initialize the input data
    initialize_DATA3D(&cnn->in_data, in_w, in_h, in_d);
    // intialize the output classes vector
    initialize_DATA1D(&cnn->out_classes, nb_classes);
    // parsing the file
    parse_CNN(filename, cnn);
    // calculating the CNN parameters
    calculate_check_params(cnn);

    return cnn;
}

int free_model(CNN *cnn) {
    int rc = IACLIB_SUCCESS;

    Layer *iterator = cnn->layers;
    while (iterator != NULL)
    {
        switch (iterator->type) {
            case CONVOLUTION:
                // free knls
                IACLIB_FREE(iterator->params.kernels.bias);
                IACLIB_FREE(iterator->params.kernels.values);
                break;
            case POOLING:
                // TODO smthg to free in pooling??
                break;
            case FC:
                // TODO test free fc
                IACLIB_FREE(iterator->params.fc.bias);
                IACLIB_FREE(iterator->params.fc.values);
                break;
            default:
                break;
        }

        // display_layer(iterator);
        // free layers
        // iterator = iterator->top;
        void* ptr =iterator->top; 
        IACLIB_FREE(iterator);
        iterator = ptr;
    }

    // free cnn out_classe
    IACLIB_FREE(cnn->out_classes.raw_data);
    // free cnn in_data
    IACLIB_FREE(cnn->in_data.raw_data);

    // free cnn
    IACLIB_FREE(cnn);

    // TODO check if mallocs in calculate_check_params(cnn);

    return rc;
}

CNN* read_model_from_json_file(const char* jsonFilePath
    , const int iWidth, const int iHeight, const int iDepth, const int nbClasses/**/
    ) {
        
    // CNN *cnn = (CNN *)malloc(sizeof(CNN));
    CNN *cnn = NULL;
    IACLIB_MALLOC(cnn, CNN, sizeof(CNN));
    if (cnn == NULL)
        return NULL;
    cnn->layers = NULL;

    // initialize the input data
    initialize_DATA3D(&cnn->in_data, iWidth, iHeight, iDepth);
    // intialize the output classes vector
    initialize_DATA1D(&cnn->out_classes, nbClasses);
    // parsing the file
    parse_CNN_from_json_file(jsonFilePath, cnn);

    // calculating the CNN parameters
    calculate_check_params(cnn);

    return cnn;
}

                                                                                                                                                                                                                                                                                                                                                                                      
LayerType str_to_layerType(char *str)
{
    if ((strcmp(str, "Convolution") == 0) || (strcmp(str, "\"Convolution\"") == 0))
        return CONVOLUTION;
    if ((strcmp(str, "Pooling") == 0) || (strcmp(str, "\"Pooling\"") == 0))
        return POOLING;
    if ((strcmp(str, "InnerProduct") == 0) || (strcmp(str, "\"InnerProduct\"") == 0))
        return FC;
    printf("%s \n", str);
    fatal_error(-111, "Uknown Layer type");
    return UNKOWN;
}

char *layerType_to_str(LayerType type)
{
    if (type == CONVOLUTION)
        return "Convolution";
    if (type == POOLING)
        return "Pooling";
    if (type == FC)
        return "InnerProduct";
    if (type == UNKOWN)
        return "Unknown";
}

Activation str_to_activationType(char *str)
{
    if (strcmp(str, "RELU") == 0) {
        return RELU;
    } else if (strcmp(str, "SIGMOID") == 0) {
        return SIGMOID;
    } else if (strcmp(str, "SOFTMAX") == 0) {
        return SOFTMAX;
    } else if (strcmp(str, "NONE") == 0) { // for test
        return -1;
    }

    printf("%s \n", str);
    fatal_error(-112, "Unknown Activation type");
    return -1;
}

char *activationType_to_str(Activation activation)
{
    switch (activation)
    {
    case RELU:
        return "ReLU";
    case SIGMOID:
        return "Sigmoid";
    case SOFTMAX:
        return "Softmax";
    default:
        break;
    }
    return "UNKNOWN";
}


char *poolingType_to_str(PoolingType type)
{
    switch (type)
    {
    case MAX:
        return "MAX";
    case AVG:
        return "AVG";
    case MIN:
        return "MIN";
    default:
        break;
    }
    return "UNKNOWN";
}

PoolingType str_to_poolingType(char *str)
{
    if (strcmp(str, "MAX") == 0)
    {
        return MAX;
    }
    else if (strcmp(str, "AVG") == 0)
    {
        return AVG;
    }
    else if (strcmp(str, "MIN") == 0)
    {
        return MIN;
    }

    printf("%s \n", str);
    fatal_error(-117, "Unknown Pooling type");
    return -1;
}


void display_kernels_minimal(CNNKernels *kernels)
{
    printf("[Kernel: width: %d, height: %d, depth: %d, stride: %d, padding: %d]\n",
           kernels->shape.width, kernels->shape.height, kernels->shape.depth, kernels->stride, kernels->padding);
}

void display_kernels_complete(CNNKernels *kernels)
{
    print_warning("this function shoud  display all the weights of the kernels");
}

void display_pool(CNNPool *pool)
{
    printf("[Pool: width %d, height %d,  stride %d, padding: %d, type : %s]\n",
           pool->shape.width, pool->shape.height, pool->stride, pool->padding, poolingType_to_str(pool->type));
}

void display_FC(CNNFc *fc)
{
    printf("[FC: Neuron Count  %d ]\n", fc->shape.length);
}

void display_Shape3D(Shape3D *shape)
{
    printf("[Shape3D: width %d, height %d, depth %d ]", shape->width, shape->height, shape->depth);
}

void display_layer(Layer *layer)
{

    printf("[Layer: \n");
    printf("\t Name: %s\n", layer->name);
    printf("\t Type: %s\n", layerType_to_str(layer->type));
    printf("\t Activation Type: %s\n", activationType_to_str(layer->activation));
    if (layer->bottom != NULL)
        printf("\t bottom: %s\n", layer->bottom->name);

    printf("\t DATA output shape:");
    display_Shape3D(&layer->data.shape);
    printf("\n \t ");
    switch (layer->type)
    {
    case CONVOLUTION:
        display_kernels_minimal(&layer->params.kernels);
        break;

    case POOLING:
        display_pool(&layer->params.pool);
        break;

    case FC:
        display_FC(&layer->params.fc);
        break;

    default:
        break;
    }
    if (layer->top != NULL)
        printf("\t top: %s\n", layer->top->name);

    printf("]\n");
}
void display_cnn(CNN *cnn)
{
    Layer *iterator = cnn->layers;
    while (iterator != NULL)
    {
        display_layer(iterator);
        iterator = iterator->top;
    }
}
Layer *find_layer(CNN *cnn, const char *layer_name)
{
    Layer *iterator = cnn->layers;
    while (iterator != NULL)
    {
        if (strcmp(layer_name, iterator->name) == 0)
            return iterator;
        iterator = iterator->top;
    }
    return NULL;
}
void parse_first_column(char *token, char *p1, char *p2)
{
    char *dot_position = strchr(token, '.'); // Find the position of the dot
    if (dot_position != NULL)
    {
        size_t length_p1 = dot_position - token;
        size_t length_p2 = strlen(token) - length_p1 - 1;
        strncpy(p1, token, length_p1);
        p1[length_p1] = '\0';
        strncpy(p2, dot_position + 1, length_p2);
        p2[length_p2] = '\0';
    }
    else
    {
        fatal_error(-55, "Invalid first column");
    }
}

bool fill_array(int size, char *token, WEIGHT_TYPE *array) {
    // printf("fill array called with size %d \n", size);
    int count = 0;
    while ((token = strtok(NULL, ",")) != NULL) {
        WEIGHT_TYPE value;
        if (sscanf(token, WEIGHT_PARSE_SIGNATURE, &value) == 1) {
            // printf("[%i]= %lf\n", count, value);
            if (count < size) {
                array[count] = value;
            
            } else {
                // printf("[%i]= %lf\n", count, value);
                return false;
            }
        }
        count++;
    }
    // printf("%s count: %i == expected size: %i?\n", __FUNCTION__, count, size);
    return count==size;
}

int CNN_kernels_params_count(CNNKernels kernels, int previous_channel_count)
{
    return previous_channel_count * kernels.shape.depth * kernels.shape.height * kernels.shape.width;
}

int layer_data_size(Layer *layer) {
    if (layer->type == CONVOLUTION || layer->type == POOLING) {
        return layer->data.shape.depth * layer->data.shape.height * layer->data.shape.width;
    } else {
        return layer->params.fc.shape.length;
    }
}

bool read_weights(CNN *cnn, const char *filename)
{
    FILE *file = fopen(filename, "r"); // Replace "your_file.csv" with your file path
    if (file == NULL) {
        fprintf(stderr, "File not found : %s", filename);
        fatal_error(-120, "Failed to open file.");
    }

    char *line = NULL;
    size_t len = 0;

    while (getline(&line, &len, file) != -1) {
        char *token;
        token = strtok(line, ",");
        // Parse the first column
        char name[50], weight_type[50];
        parse_first_column(token, name, weight_type);

        Layer *current_layer = find_layer(cnn, name);
        if (current_layer == NULL) {
            printf("Layer name : %s \n", name);
            fatal_error(-113, "Failed to find the layer");
        }

        // check the type to know what to fill
        if (current_layer->type == CONVOLUTION) {
            if (strcmp(weight_type, "weight") == 0) {
                // printf("CONVOLUTION - WEIGHT:\n");
                if (!fill_array(current_layer->params.kernels.values_size, token, current_layer->params.kernels.values)) {
                    fatal_error(-114, "Failed to fill weight for the current convolution layer");
                }
            }
            if (strcmp(weight_type, "bias") == 0) {
                // printf("CONVOLUTION - BIAS:\n");
                if (!fill_array(current_layer->params.kernels.shape.depth, token, current_layer->params.kernels.bias)) {
                    fatal_error(-115, "Failed to fill bias for the current convolution layer");
                }
            }
        } else if (current_layer->type == FC) {
            if (strcmp(weight_type, "weight") == 0) {
                // printf("FC - WEIGHT:\n");
                if (!fill_array(current_layer->params.fc.values_size, token, current_layer->params.fc.values)) {
                    fatal_error(-116, "Failed to fill weight for the current fc layer");
                }
            }
            if (strcmp(weight_type, "bias") == 0) {
                // printf("FC - BIAS:\n");
                if (!fill_array(current_layer->params.fc.shape.length, token, current_layer->params.fc.bias)) {
                    fatal_error(-118, "Failed to fill bias for the current fc layer");
                }
            }
        } else {
            fatal_error(-1, "Unkown paramter to parse");
        }
    }
    free(line);
    fclose(file);

    return true;
}


int read_layer_input_shape_from_csv_file(int* shape, int shapeSize, const char* layerName, const char* filename) {
    // printf("filename: %s\n", filename);
    FILE *file = fopen(filename, "r"); // Replace "your_file.csv" with your file path
    if (file == NULL) {
        fprintf(stderr, "File not found : %s", filename);
        fatal_error(-120, "Failed to open file.");
    }

    char *line = NULL;
    size_t len = 0;

    while (getline(&line, &len, file) != -1) {
        char *token;
        token = strtok(line, ",");
        // printf("layer: %s\n", token);
        if (strcmp(layerName, token)==0) {
            int count=0;
            while ((token = strtok(NULL, ",")) != NULL) {
                // printf("%s\n",token);
                int value;
                if (sscanf(token, "%i", &value) == 1) {
                    if (count < shapeSize) {
                        shape[count] = value;
                    } else {
                        return false;
                    }
                }
                count++;
            }
        }
    }
    free(line);
    fclose(file);
    // printf("%s done\n", __FUNCTION__);
    return true;
}

int read_ints_from_csv_file(int* data, int size, const char* filename) {
    // LOGF("%s|filename: %s\n", __FUNCTION__, filename);
    WARNF("Func: %s is deprecated\n", __FUNCTION__);
    // printf("filename: %s\n", filename);
    FILE *file = fopen(filename, "r"); // Replace "your_file.csv" with your file path
    if (file == NULL) {
        fprintf(stderr, "File not found : %s", filename);
        fatal_error(-120, "Failed to open file.");
    }

    char *line = NULL;
    size_t len = 0;

    while (getline(&line, &len, file) != -1) {
        char *token;
        token = strtok(line, ",");
        // The first column is the channel number/id
        // printf("line: %s\n", token);
        int count=0;
        while ((token = strtok(NULL, ",")) != NULL) {
            // printf("%s\n",token);
            int value;
            if (sscanf(token, "%i", &value) == 1) {
                if (count < size) {
                    data[count] = value;
                } else {
                    return false;
                }
            }
            count++;
        }
    }
    free(line);
    fclose(file);
    // printf("%s done\n", __FUNCTION__);
    return true;
}

int read_layer_data3D_from_csv_file(DATA3D* data, const char* layerName, const char* filename) {
    // LOGF("%s|filename: %s\n", __FUNCTION__, filename);
    FILE *file = fopen(filename, "r"); // Replace "your_file.csv" with your file path
    if (file == NULL) {
        fprintf(stderr, "File not found : %s", filename);
        fatal_error(-120, "Failed to open file.");
    }

    char *line = NULL;
    size_t len = 0;

    while (getline(&line, &len, file) != -1)
    {
        char *token;
        token = strtok(line, ",");
        // The first column is the channel number/id
        // printf("len %li   line: %s\n", len, token);
        if (strcmp(layerName, token)==0) {
            if (!fill_array(data->shape.width * data->shape.height * data->shape.depth , line, data->raw_data)){
                char msg[1024];
                sprintf(msg,"Failed to fill data3D from file %s", filename);
                fatal_error(-222, msg);
            }
        }
    }
    free(line);
    fclose(file);
    // printf("%s done\n", __FUNCTION__);
    return true;
}


int read_data3D_from_csv_file(DATA3D* data, const char* filename) {
    // LOGF("%s|filename: %s\n", __FUNCTION__, filename);
    WARNF("Func: %s is deprecated\n", __FUNCTION__);
    FILE *file = fopen(filename, "r"); // Replace "your_file.csv" with your file path
    if (file == NULL) {
        fprintf(stderr, "File not found : %s", filename);
        fatal_error(-120, "Failed to open file.");
    }

    char *line = NULL;
    size_t len = 0;

    while (getline(&line, &len, file) != -1)
    {
        char *token;
        token = strtok(line, ",");
        // The first column is the channel number/id
        printf("len %li   line: %s\n", len, token);
        if (!fill_array(data->shape.width * data->shape.height * data->shape.depth , line, data->raw_data)){
            char msg[1024];
            sprintf(msg,"Failed to fill data3D from file %s", filename);
            fatal_error(-212, msg);
        }
    }
    free(line);
    fclose(file);
    // printf("%s done\n", __FUNCTION__);
    return true;
}



int readRawBytes(char* filepath, unsigned char* outputBuffer, size_t bytesSize) {
    int rc = 0;
	FILE* file = fopen(filepath, "rb");
    if (file == NULL) {
        printf("File not found or smthg went wrong with file access.\n  File: %s\nExiting...\n"
            , filepath);
        exit(0);
    }
    int bytesCount = fread(outputBuffer, 1, bytesSize, file);
	if (bytesCount != bytesSize) {
		printf("WTF 1!\n");
		rc=1;
	}
    return rc;
}

int writeRawBytes(char* filepath, unsigned char* inputBuffer, size_t bytesSize) {
    int rc = 0;
	FILE* file = fopen(filepath, "wb");
    if (file == NULL) {
        printf("File not found or smthg went wrong with file access.\n  File: %s\nExiting...\n"
            , filepath);
        exit(0);
    }
    int bytesCount = fwrite(inputBuffer, 1, bytesSize, file);
	if (bytesCount != bytesSize) {
		printf("%s : WTF 2!\n", __FUNCTION__);
		rc=1;
	}
    return rc;
}
