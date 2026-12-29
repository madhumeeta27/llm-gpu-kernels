/* Post-run correction for the archived AI attempt; not the model's original output. */
#define DOT_THREADS 256
#define DOT_MAX_BLOCKS 1024

__device__ __forceinline__ float warp_sum(float value)
{
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_down_sync(0xffffffff, value, offset);
    return value;
}

__device__ __forceinline__ float block_sum(float value)
{
    __shared__ float warp_part[DOT_THREADS / 32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    value = warp_sum(value);
    if (lane == 0) warp_part[warp] = value;
    __syncthreads();
    value = threadIdx.x < DOT_THREADS / 32 ? warp_part[lane] : 0.0f;
    if (warp == 0) value = warp_sum(value);
    return value;
}

__global__ void dot_partial(const float *x, const float *y, float *partial, int n)
{
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x)
        sum += x[i] * y[i];
    sum = block_sum(sum);
    if (threadIdx.x == 0) partial[blockIdx.x] = sum;
}

__global__ void dot_final(const float *partial, float *result, int blocks)
{
    float sum = 0.0f;
    for (int i = threadIdx.x; i < blocks; i += blockDim.x)
        sum += partial[i];
    sum = block_sum(sum);
    if (threadIdx.x == 0) result[0] = sum;
}

void dot(float *result, const float *x, const float *y, int n)
{
    static float *partial = nullptr;
    if (!partial) cudaMalloc(&partial, DOT_MAX_BLOCKS * sizeof(float));

    int device = 0;
    int multiprocessors = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device);
    int blocks = multiprocessors * 8;
    if (blocks > DOT_MAX_BLOCKS) blocks = DOT_MAX_BLOCKS;

    dot_partial<<<blocks, DOT_THREADS>>>(x, y, partial, n);
    dot_final<<<1, DOT_THREADS>>>(partial, result, blocks);
}
