// Illustrative "typical first try" written by hand for the demo. Not model output.
// Correct, but every thread re-reads all bodies from global memory and uses 1/sqrtf.
#include <math.h>

__global__ void nbody_kernel(float *new_pos, float *new_vel, const float *pos,
                             const float *vel, float dt, float eps2, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float px = pos[4 * i], py = pos[4 * i + 1], pz = pos[4 * i + 2];
    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    for (int j = 0; j < n; j++) {
        float dx = pos[4 * j] - px, dy = pos[4 * j + 1] - py, dz = pos[4 * j + 2] - pz;
        float r2 = dx * dx + dy * dy + dz * dz + eps2;
        float inv = 1.0f / sqrtf(r2);
        float s = pos[4 * j + 3] * inv * inv * inv;
        ax += dx * s; ay += dy * s; az += dz * s;
    }
    float vx = vel[4 * i] + dt * ax, vy = vel[4 * i + 1] + dt * ay, vz = vel[4 * i + 2] + dt * az;
    new_vel[4 * i] = vx; new_vel[4 * i + 1] = vy; new_vel[4 * i + 2] = vz; new_vel[4 * i + 3] = 0.0f;
    new_pos[4 * i] = px + dt * vx; new_pos[4 * i + 1] = py + dt * vy;
    new_pos[4 * i + 2] = pz + dt * vz; new_pos[4 * i + 3] = pos[4 * i + 3];
}

void nbody(float *new_pos, float *new_vel, const float *pos, const float *vel,
           float dt, float eps2, int n)
{
    int threads = 256;
    nbody_kernel<<<(n + threads - 1) / threads, threads>>>(new_pos, new_vel, pos, vel, dt, eps2, n);
}
