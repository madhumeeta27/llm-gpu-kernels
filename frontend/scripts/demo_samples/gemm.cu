// Illustrative "typical first try" written by hand for the demo. Not model output.
// One thread per output, every operand read from global memory: no data reuse.
__global__ void gemm_kernel(float *C, const float *A, const float *B, int n)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n && col < n) {
        float sum = 0.0f;
        for (int k = 0; k < n; k++)
            sum += A[row * n + k] * B[k * n + col];
        C[row * n + col] = sum;
    }
}

void gemm(float *C, const float *A, const float *B, int n)
{
    dim3 block(16, 16);
    dim3 grid((n + 15) / 16, (n + 15) / 16);
    gemm_kernel<<<grid, block>>>(C, A, B, n);
}
