#ifndef TEST_TOOLS_H
#define TEST_TOOLS_H

#include <iostream>
#include <fstream>

#include <data.h>


#define TEST_SUCCESS    1
#define TEST_OK_IN_NUMERICAL_TOLERANCE 0
#define TEST_FAIL       -1
#define TEST_EPSILON    0.000001

#ifdef __cplusplus
extern "C" {
#endif


constexpr int input_shape_width = 3;
constexpr int input_shape_height = 3;
constexpr int input_shape_depth = 1;
constexpr int kernel_shape_width = 2;
constexpr int kernel_shape_height = 2;
constexpr int kernel_shape_depth = 2;
constexpr int num_output_neurons = 2;
constexpr int nb_classes = 2;

extern char model_path[];
extern char model_parameters_path[];
extern char conv1[];
extern char pool1[];
extern char fc1[];


void create_matrix(DATA3D *input_data, int height, int width, int depth);

/******************************************************************
 * @brief Bit-accurate comparition between 2 buffers/tables. Mostly usefull for bitaccuracy tests ofc.
 * @param pA Pointer to buffer A
 * @param pB Pointer to buffer B
 * @param lengthInBytes Length in bytes of buffers. Note: A and B must have the same bytes length.
 * @return TEST_SUCCESS if equal or TEST_FAIL if there is at least one diff
 */
int comp2Buffs( void* pA, void* pB, const int lengthInBytes);

/******************************************************************
 * @brief Log out a bit-accurate comparition between 2 buffers/tables. Mostly usefull for bitaccuracy tests ofc.
 * @param nameA Name of A
 * @param pA Pointer to buffer A
 * @param nameB Name of B
 * @param pB Pointer to buffer B
 * @param lengthInBytes Length in bytes of buffers. Note: A and B must have the same bytes length.
 * @return TEST_SUCCESS if equal or TEST_FAIL if there is at least one diff
 */
int logComp2Buffs( void* pA, const char* nameA, void* pB, const char* nameB, const int lengthInBytes);

int logComp2Floats( float* pA, const char* nameA, float* pB, const char* nameB, const int size);
int comp2Floats( float* pA, float* pB, const int size);

int logComp2Doubles( double* pA, const char* nameA, double* pB, const char* nameB, const int size);
int comp2Doubles( double* pA, double* pB, const int size);


#ifdef __cplusplus
}
#endif



#endif