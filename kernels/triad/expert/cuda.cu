/* Expert CUDA version. All pointers are device pointers.
 * Grid-stride loop with float4 vector loads when n is a multiple of 4. */
__global__ void triad_vec4(float4 *a, const float4 *__restrict__ b,
                           const float4 *__restrict__ c, float s, int n4)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4;
         i += blockDim.x * gridDim.x) {
        float4 bv = b[i], cv = c[i], r;
        r.x = bv.x + s * cv.x; r.y = bv.y + s * cv.y;
        r.z = bv.z + s * cv.z; r.w = bv.w + s * cv.w;
        a[i] = r;
    }
}

__global__ void triad_scalar(float *a, const float *__restrict__ b,
                             const float *__restrict__ c, float s, int start, int n)
{
    for (int i = start + blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x)
        a[i] = b[i] + s * c[i];
}

void triad(float *a, const float *b, const float *c, float s, int n)
{
    int dev, sms;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    const int threads = 256;
    const int blocks = sms * 8;
    int n4 = n / 4;
    if (n4 > 0)
        triad_vec4<<<blocks, threads>>>((float4 *)a, (const float4 *)b,
                                         (const float4 *)c, s, n4);
    if (n4 * 4 < n)
        triad_scalar<<<1, threads>>>(a, b, c, s, n4 * 4, n);
}
