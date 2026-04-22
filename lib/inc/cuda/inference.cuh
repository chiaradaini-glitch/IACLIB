#ifndef IACLIB_INFERENCE_CUH__
#define IACLIB_INFERENCE_CUH__

#include "../inc/tools.h"
// #include "../inc/data.h"
// #include "../inc/conv.h"
// #include "../inc/pooling.h"
// #include "../inc/fc.h"

// #ifdef __cplusplus
// extern "C" {
// #endif


int cuInference_init(const CNN* cnn, Shape3D* const inputShape, const int granularity);

bool cuInference(CNN *cnn, DATA3D *input_matrix);


int cuInference_clean(CNN* cnn);















// #ifdef __cplusplus
// }
// #endif


















#endif // IACLIB_INFERENCE_CUH__