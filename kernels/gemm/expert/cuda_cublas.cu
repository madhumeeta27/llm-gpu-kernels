/* Vendor-library baseline (cuBLAS SGEMM). The strongest fair baseline for gemm.
 * LINK: -lcublas */
#include <cublas_v2.h>

void gemm(float *C, const float *A, const float *B, int n)
{
    static cublasHandle_t h = 0;
    if (!h) cublasCreate(&h);
    const float one = 1.0f, zero = 0.0f;
    /* Row-major C = A*B is column-major C^T = B^T * A^T. */
    cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, B, n, A, n, &zero, C, n);
}
