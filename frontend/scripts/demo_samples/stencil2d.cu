// Illustrative "typical first try" written by hand for the demo. Not model output.
// Threads mapped with x = row, so neighbouring threads read addresses nx apart.
__global__ void stencil_kernel(float *out, const float *inp, int nx, int ny)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // row
    int j = blockIdx.y * blockDim.y + threadIdx.y;   // column
    if (i >= ny || j >= nx) return;
    int k = i * nx + j;
    if (i == 0 || j == 0 || i == ny - 1 || j == nx - 1)
        out[k] = inp[k];
    else
        out[k] = 0.25f * (inp[k - nx] + inp[k + nx] + inp[k - 1] + inp[k + 1]);
}

void stencil2d(float *out, const float *inp, int nx, int ny)
{
    dim3 block(16, 16);
    dim3 grid((ny + 15) / 16, (nx + 15) / 16);
    stencil_kernel<<<grid, block>>>(out, inp, nx, ny);
}
