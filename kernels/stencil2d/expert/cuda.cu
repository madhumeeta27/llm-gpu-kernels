/* Expert CUDA version: 32x8 thread blocks, each thread computes 4 rows,
 * shared-memory tile with a one-cell halo so neighbours are loaded once. */
#define BX 32
#define BY 8
#define RPT 4               /* rows per thread */
#define TY (BY * RPT)       /* tile height */

__global__ void stencil_tile(float *__restrict__ out, const float *__restrict__ inp,
                             int nx, int ny)
{
    __shared__ float t[TY + 2][BX + 2];
    int gx = blockIdx.x * BX + threadIdx.x;
    int gy0 = blockIdx.y * TY;

    /* Load the tile plus halo. */
    for (int ly = threadIdx.y; ly < TY + 2; ly += BY) {
        int gy = gy0 + ly - 1;
        for (int lx = threadIdx.x; lx < BX + 2; lx += BX) {
            int gxx = blockIdx.x * BX + lx - 1;
            float v = 0.0f;
            if (gy >= 0 && gy < ny && gxx >= 0 && gxx < nx) v = inp[gy * nx + gxx];
            t[ly][lx] = v;
        }
    }
    __syncthreads();

    if (gx >= nx) return;
    for (int r = 0; r < RPT; r++) {
        int ly = threadIdx.y + r * BY + 1;
        int gy = gy0 + ly - 1;
        if (gy >= ny) break;
        int lx = threadIdx.x + 1;
        int k = gy * nx + gx;
        if (gy == 0 || gx == 0 || gy == ny - 1 || gx == nx - 1)
            out[k] = t[ly][lx];
        else
            out[k] = 0.25f * (t[ly - 1][lx] + t[ly + 1][lx] + t[ly][lx - 1] + t[ly][lx + 1]);
    }
}

void stencil2d(float *out, const float *inp, int nx, int ny)
{
    dim3 block(BX, BY);
    dim3 grid((nx + BX - 1) / BX, (ny + TY - 1) / TY);
    stencil_tile<<<grid, block>>>(out, inp, nx, ny);
}
