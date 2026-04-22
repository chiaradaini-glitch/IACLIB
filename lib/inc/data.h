#ifndef DATA_H
#define DATA_H

#include <stdbool.h>

#define USE_FLOAT_TYPE

// CNN Parameters
// ari: TODO clarify the whole float types tradeoff/mgmt
// ari: TODO promote output to double type if one of the types is double?

#ifndef USE_FLOAT_TYPE
#define WEIGHT_TYPE double
#define DATA_TYPE double
#define WEIGHT_PARSE_SIGNATURE "%lf"
#else
#define WEIGHT_TYPE float
#define DATA_TYPE float
#define WEIGHT_PARSE_SIGNATURE "%f"
#endif


typedef struct
{
    int length;
} Shape1D;

typedef struct
{
    int width, height;
} Shape2D;

typedef struct
{
    int width, height, depth;
} Shape3D;

typedef struct
{
    int width, height, depth, num_images;
} Shape4D; // CHIARA: created in order to read the data set of images

typedef struct
{
    Shape2D shape;
    DATA_TYPE *raw_data;
} DATA2D;

typedef struct
{
    Shape1D shape;
    DATA_TYPE *raw_data;
} DATA1D;

typedef struct
{
    Shape3D shape;
    DATA_TYPE *raw_data;
} DATA3D;

typedef struct
{
    Shape4D shape;
    DATA_TYPE *raw_data;
} DATA4D; // CHIARA: DATA4D is for the batch of images

#endif