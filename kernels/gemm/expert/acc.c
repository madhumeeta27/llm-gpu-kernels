/* Expert OpenACC version: 2D tiling of the output so the compiler can keep
 * reused values in fast memory; k loop is sequential per output element. */
void gemm(float *restrict C, const float *restrict A, const float *restrict B, int n)
{
#pragma acc parallel loop tile(32, 32) present(C[0:n*n], A[0:n*n], B[0:n*n])
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
#pragma acc loop seq
            for (int k = 0; k < n; k++)
                sum += A[i * n + k] * B[k * n + j];
            C[i * n + j] = sum;
        }
}
