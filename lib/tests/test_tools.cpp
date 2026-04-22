#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include "../inc/data.h"
#include "../inc/tools.h"
#include "test_tools.h"


char model_path[]           = "./model/TEST/model_cnn.dat";
char model_parameters_path[]= "./model/TEST/model_parameters_test.csv";
char conv1[] = "conv1";
char pool1[] = "pool1";
char fc1[] = "fc1";



/// @brief 
/// @param input_data 
/// @param height 
/// @param width 
/// @param depth 
void create_matrix(DATA3D *input_data, int height, int width, int depth) {
    input_data->shape.width = width;
    input_data->shape.height = height;
    input_data->shape.depth = depth;
    initialize_DATA3D(input_data, height, width, depth);
}



/******************************************************************
 * @brief Bit-accurate comparition between 2 buffers/tables. Mostly usefull for bitaccuracy tests ofc.
 * @param pA Pointer to buffer A
 * @param pB Pointer to buffer B
 * @param lengthInBytes Length in bytes of buffers. Note: A and B must have the same bytes length.
 * @return TEST_SUCCESS if equal or TEST_FAIL if there is at least one diff
 */
int comp2Buffs( void* pA, void* pB, const int lengthInBytes) {
    int rc = TEST_SUCCESS;
    for (int i=0; i<lengthInBytes; i++) {
        if(((unsigned char*)pA)[i] != ((unsigned char*)pB)[i]) {
            rc = TEST_FAIL;
            break;
        }
    }
    return rc;
}

int comp2Floats( float* pA, float* pB, const int size) {
    int rc = TEST_SUCCESS;
    int diffCount=0;
    for (int i=0; i<size; i++) {
        if(pA[i] != pB[i]) {
            // printf("\t=/=| diff= %lf    with    A[%i]= %lf    =/=     B[%i]= %lf\n", pA[i]-pB[i], i, pA[i], i, pB[i]);
            if (fabs(pA[i]-pB[i]) >= TEST_EPSILON) {
                rc = TEST_FAIL;
                diffCount++;
                printf("\t=/=| diff= %lf    with    A[%i]= %lf    =/=     B[%i]= %lf\n", pA[i]-pB[i], i, pA[i], i, pB[i]);
            } else {
                if (rc!=TEST_FAIL){
                    rc = TEST_OK_IN_NUMERICAL_TOLERANCE;
                }
                // printf("\t~= | diff < EPSILON    with    A[%i]= %lf    =/=     B[%i]= %lf\n", i, pA[i], i, pB[i]);
            }
            // break;
        }
    }
    if (rc == TEST_FAIL) {
        printf("%s:  %i/%i (%i%%) diffs over TEST_EPSILON (%e)\n", __FUNCTION__, diffCount, size, ((int)(((float)diffCount/(float)size)*100.f)), TEST_EPSILON);
    }
    return rc;
}

int comp2Doubles( double* pA, double* pB, const int size) {
    int rc = TEST_SUCCESS;
    int diffCount=0;
    for (int i=0; i<size; i++) {
        if(pA[i] != pB[i]) {
            // printf("\t=/=| diff= %lf    with    A[%i]= %lf    =/=     B[%i]= %lf\n", pA[i]-pB[i], i, pA[i], i, pB[i]);
            if (fabs(pA[i]-pB[i]) >= TEST_EPSILON) {
                rc = TEST_FAIL;
                diffCount++;
                // printf("\t=/=| diff= %lf    with    A[%i]= %lf    =/=     B[%i]= %lf\n", pA[i]-pB[i], i, pA[i], i, pB[i]);
            } else {
                if (rc == TEST_SUCCESS){
                    rc = TEST_OK_IN_NUMERICAL_TOLERANCE;
                }
                // printf("\t~= | diff < EPSILON    with    A[%i]= %lf    =/=     B[%i]= %lf\n", i, pA[i], i, pB[i]);
            }
            // break;
        }
    }
    if (rc == TEST_FAIL) {
        printf("%s:  %i/%i (%i%%) diffs over TEST_EPSILON (%e)\n", __FUNCTION__, diffCount, size, ((int)(((float)diffCount/(float)size)*100.f)), TEST_EPSILON);
    }
    return rc;
}

/******************************************************************
 * @brief Log out a bit-accurate comparition between 2 buffers/tables. Mostly usefull for bitaccuracy tests ofc.
 * @param nameA Name of A
 * @param pA Pointer to buffer A
 * @param nameB Name of B
 * @param pB Pointer to buffer B
 * @param lengthInBytes Length in bytes of buffers. Note: A and B must have the same bytes length.
 * @return TEST_SUCCESS if equal or TEST_FAIL if there is at least one diff
 */
int logComp2Buffs( void* pA, const char* nameA, void* pB, const char* nameB, const int lengthInBytes) {
    int rc = comp2Buffs(pA,pB,lengthInBytes);
    if (rc == TEST_SUCCESS) {
        printf(ANSI_COLOR_GREEN "===| Bytes of %s equals %s" ANSI_COLOR_RESET "\n", nameA, nameB);
    } else {
        printf(ANSI_COLOR_YELLOW "=/=| Bytes of %s have DIFFs with %s" ANSI_COLOR_RESET "\n", nameA, nameB);
    }
    return rc;
}

int logComp2Floats( float* pA, const char* nameA, float* pB, const char* nameB, const int size) {
    int rc = comp2Floats(pA,pB,size);
    if (rc == TEST_SUCCESS) {
        printf(ANSI_COLOR_GREEN "===| Floats of %s equals %s" ANSI_COLOR_RESET "\n", nameA, nameB);
    } else if (rc == TEST_OK_IN_NUMERICAL_TOLERANCE) {
        printf(ANSI_COLOR_YELLOW " ~=| Floats of %s have DIFFs with %s\n\tBut below tolerances (with Epsilon=%e)" ANSI_COLOR_RESET "\n", nameA, nameB, TEST_EPSILON);
    } else {
        printf(ANSI_COLOR_RED "=/=| Floats of %s have DIFFs with %s" ANSI_COLOR_RESET "\n", nameA, nameB);
    }
    return rc;
}

int logComp2Doubles( double* pA, const char* nameA, double* pB, const char* nameB, const int size) {
    int rc = comp2Doubles(pA,pB,size);
    if (rc == TEST_SUCCESS) {
        printf("===| Doubles of %s equals %s\n", nameA, nameB);
    } else if (rc == TEST_OK_IN_NUMERICAL_TOLERANCE) {
        printf("~=| Doubles of %s have DIFFs with %s\n\tBut below tolerances (with Epsilon=%e)\n", nameA, nameB, TEST_EPSILON);
    } else {
        printf("=/=| Doubles of %s have DIFFs with %s\n", nameA, nameB);
    }
    return rc;
}

