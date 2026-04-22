

#include "../inc/cuda/tools.cuh"





// TODO: better when we'll have the time
__global__ void cuSoftmax(DATA_TYPE* ioData, const int size) {
	// get max
	DATA_TYPE maxVal = ioData[0];
	for (int i = 1; i < size; ++i) {
		DATA_TYPE iVal = ioData[i];
		maxVal = (iVal > maxVal)?iVal:maxVal;
	}
    // printf("maxVal: %lf", maxVal);
	DATA_TYPE sum = 0.f;
	for (int i = 0; i < size; ++i) {
		DATA_TYPE expVal = expf(ioData[i] - maxVal);
		sum += expVal;
		ioData[i] = expVal;
	}

	for (int i = 0; i < size; ++i) {
		ioData[i] /= sum;
	}
}