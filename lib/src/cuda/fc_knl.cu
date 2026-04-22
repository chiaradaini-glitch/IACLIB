#include "../inc/cuda/fc.cuh"


/*******************************************************************************
 * @brief 
 * @param params Pointer to FC parameters (CuFcParams struct)
 * @return void
*******************************************************************************/

__global__ void FC_GLOBALMEM_FLAT(const CuFcParams* params) {

	const int iSize	= params->iSize;
        // const int oSize	= params->oSize;

	const WEIGHT_TYPE*	bias	= params->deviceBiasData; // TODO localize values
	const DATA_TYPE* 	iData	= params->deviceInput.raw_data;
	const WEIGHT_TYPE*	wData	= params->deviceWeightsData;
	DATA_TYPE* 	        oData	= params->deviceOutput.raw_data;


	int granularity = params->cuBlockGridParams.granularity;

	for (int g = 0; g < granularity; ++g){
		int oIdx = (threadIdx.x + blockIdx.x * blockDim.x)*granularity + g;
                DATA_TYPE sum = bias[oIdx];
                // printf("bias[%i]: %lf\n", oIdx, bias[oIdx]);
                for(int i = 0; i < iSize; ++i) {
                        // printf("%i | i: %lf    w: %lf\n", i, iData[i], wData[oIdx*iSize +i]);
                        sum += iData[i] * wData[oIdx*iSize +i];
                }
///////////////////////////////////////////////////////////////////////
#if defined(IACLIB_FC_ACTIVATION_RELU)
                oData[oIdx] = sum * (sum>0.f);
#endif
#if defined(IACLIB_FC_ACTIVATION_SIGMOID)
                oData[oIdx] = 1.f / (1.f + exp(-sum));
#endif
#if defined(IACLIB_FC_ACTIVATION_SOFTMAX)
                oData[oIdx] = sum;
                // NOTE: softmax will be done after/outside this kernel for now
#endif
#if defined(IACLIB_FC_ACTIVATION_NONE)
                oData[oIdx] = sum;
#endif
                // printf("sum: %lf     oData[%i]: %lf\n", sum, oIdx, oData[oIdx]);
///////////////////////////////////////////////////////////////////////
	}
}
