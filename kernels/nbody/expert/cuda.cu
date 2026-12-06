/* Expert CUDA version: one thread per body, bodies streamed through shared
 * memory in tiles of the block size, float4 loads, rsqrtf. */
#define NB_THREADS 256

__global__ void nbody_tile(float4 *__restrict__ new_pos, float4 *__restrict__ new_vel,
                           const float4 *__restrict__ pos, const float4 *__restrict__ vel,
                           float dt, float eps2, int n)
{
    __shared__ float4 sh[NB_THREADS];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float4 pi = (i < n) ? pos[i] : make_float4(0, 0, 0, 0);
    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    for (int base = 0; base < n; base += NB_THREADS) {
        int j = base + threadIdx.x;
        sh[threadIdx.x] = (j < n) ? pos[j] : make_float4(0, 0, 0, 0);  /* mass 0 pads */
        __syncthreads();
#pragma unroll 8
        for (int t = 0; t < NB_THREADS; t++) {
            float4 pj = sh[t];
            float dx = pj.x - pi.x, dy = pj.y - pi.y, dz = pj.z - pi.z;
            float r2 = dx * dx + dy * dy + dz * dz + eps2;
            float inv = rsqrtf(r2);
            float s = pj.w * inv * inv * inv;
            ax += dx * s; ay += dy * s; az += dz * s;
        }
        __syncthreads();
    }
    if (i < n) {
        float4 v = vel[i];
        v.x += dt * ax; v.y += dt * ay; v.z += dt * az; v.w = 0.0f;
        new_vel[i] = v;
        new_pos[i] = make_float4(pi.x + dt * v.x, pi.y + dt * v.y, pi.z + dt * v.z, pi.w);
    }
}

void nbody(float *new_pos, float *new_vel, const float *pos, const float *vel,
           float dt, float eps2, int n)
{
    int blocks = (n + NB_THREADS - 1) / NB_THREADS;
    nbody_tile<<<blocks, NB_THREADS>>>((float4 *)new_pos, (float4 *)new_vel,
                                       (const float4 *)pos, (const float4 *)vel, dt, eps2, n);
}
