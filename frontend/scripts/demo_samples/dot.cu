// Illustrative "typical first try" written by hand for the demo. Not model output.
// One atomicAdd per thread: correct, but every thread fights over one address.
__global__ void dot_kernel(float *result, const float *x, const float *y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(result, x[i] * y[i]);
}

void dot(float *result, const float *x, const float *y, int n)
{
    cudaMemset(result, 0, sizeof(float));
    int threads = 256;
    dot_kernel<<<(n + threads - 1) / threads, threads>>>(result, x, y, n);
}
