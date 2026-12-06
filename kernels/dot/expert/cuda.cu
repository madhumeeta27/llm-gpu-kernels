/* Expert CUDA version: grid-stride partial sums, warp shuffles, one block
 * partial per block, then a second single-block pass. No atomics, so the
 * result is deterministic. */
#define DOT_THREADS 256
#define DOT_MAX_BLOCKS 1024

__device__ __forceinline__ float warp_sum(float v)
{
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float block_sum(float v)
{
    __shared__ float warp_part[DOT_THREADS / 32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) warp_part[wid] = v;
    __syncthreads();
    v = (threadIdx.x < DOT_THREADS / 32) ? warp_part[lane] : 0.0f;
    if (wid == 0) v = warp_sum(v);
    return v;
}

__global__ void dot_partial(const float *__restrict__ x, const float *__restrict__ y,
                            float *partial, int n)
{
    float acc = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x)
        acc += x[i] * y[i];
    acc = block_sum(acc);
    if (threadIdx.x == 0) partial[blockIdx.x] = acc;
}

__global__ void dot_final(const float *partial, float *result, int m)
{
    float acc = 0.0f;
    for (int i = threadIdx.x; i < m; i += blockDim.x) acc += partial[i];
    acc = block_sum(acc);
    if (threadIdx.x == 0) result[0] = acc;
}

void dot(float *result, const float *x, const float *y, int n)
{
    static float *partial = 0;
    if (!partial) cudaMalloc(&partial, DOT_MAX_BLOCKS * sizeof(float));
    int dev, sms;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    int blocks = sms * 8;
    if (blocks > DOT_MAX_BLOCKS) blocks = DOT_MAX_BLOCKS;
    dot_partial<<<blocks, DOT_THREADS>>>(x, y, partial, n);
    dot_final<<<1, DOT_THREADS>>>(partial, result, blocks);
}
