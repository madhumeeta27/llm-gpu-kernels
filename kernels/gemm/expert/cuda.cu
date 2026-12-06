/* Expert hand-written CUDA version: 64x64 block tile, 16-deep k tile in
 * shared memory, each of 256 threads computes a 4x4 register tile.
 * (gemm/expert/cuda_cublas.cu holds the vendor-library baseline.) */
#define BM 64
#define BN 64
#define BK 16
#define TM 4
#define TN 4

__global__ void __launch_bounds__(256)
gemm_tiled(float *__restrict__ C, const float *__restrict__ A,
           const float *__restrict__ B, int n)
{
    __shared__ float As[BK][BM + 4];   /* A tile stored transposed */
    __shared__ float Bs[BK][BN];
    int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < n; k0 += BK) {
        for (int e = threadIdx.x; e < BM * BK; e += 256) {
            int r = e / BK, c = e % BK, gr = row0 + r, gc = k0 + c;
            As[c][r] = (gr < n && gc < n) ? A[gr * n + gc] : 0.0f;
        }
        for (int e = threadIdx.x; e < BK * BN; e += 256) {
            int r = e / BN, c = e % BN, gr = k0 + r, gc = col0 + c;
            Bs[r][c] = (gr < n && gc < n) ? B[gr * n + gc] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; k++) {
            float a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM; i++) a[i] = As[k][ty * TM + i];
#pragma unroll
            for (int j = 0; j < TN; j++) b[j] = Bs[k][tx + j * 16];
#pragma unroll
            for (int i = 0; i < TM; i++)
#pragma unroll
                for (int j = 0; j < TN; j++) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) {
            int r = row0 + ty * TM + i, c = col0 + tx + j * 16;
            if (r < n && c < n) C[r * n + c] = acc[i][j];
        }
}

void gemm(float *C, const float *A, const float *B, int n)
{
    dim3 grid((n + BN - 1) / BN, (n + BM - 1) / BM);
    gemm_tiled<<<grid, 256>>>(C, A, B, n);
}
