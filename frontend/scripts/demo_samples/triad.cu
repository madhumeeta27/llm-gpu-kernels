// Illustrative "typical first try" written by hand for the demo. Not model output.
__global__ void triad_kernel(float *a, const float *b, const float *c, float s, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = b[i] + s * c[i];
}

void triad(float *a, const float *b, const float *c, float s, int n)
{
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    triad_kernel<<<blocks, threads>>>(a, b, c, s, n);
}
