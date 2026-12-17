#include <cuda_runtime.h>

#define BLOCK_SIZE 256
#define SHARED_SIZE (BLOCK_SIZE * 4)

__global__ void nbody_kernel(float *new_pos, float *new_vel, const float *pos, const float *vel,
                              float dt, float eps2, int n) {
    extern __shared__ float shared_data[];

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.x + threadIdx.x;

    float px = pos[4 * i], py = pos[4 * i + 1], pz = pos[4 * i + 2];
    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    float vx = vel[4 * i], vy = vel[4 * i + 1], vz = vel[4 * i + 2];
    float mass = pos[4 * i + 3];

    if (j < n) {
        float dx = pos[4 * j] - px, dy = pos[4 * j + 1] - py, dz = pos[4 * j + 2] - pz;
        float r2 = dx * dx + dy * dy + dz * dz + eps2;
        float inv = 1.0f / sqrtf(r2);
        float s = mass * inv * inv * inv;
        shared_data[4 * threadIdx.x] = dx * s;
        shared_data[4 * threadIdx.x + 1] = dy * s;
        shared_data[4 * threadIdx.x + 2] = dz * s;
        shared_data[4 * threadIdx.x + 3] = 0.0f;
    } else {
        shared_data[4 * threadIdx.x] = 0.0f;
        shared_data[4 * threadIdx.x + 1] = 0.0f;
        shared_data[4 * threadIdx.x + 2] = 0.0f;
        shared_data[4 * threadIdx.x + 3] = 0.0f;
    }

    __syncthreads();

    for (int k = 0; k < blockDim.x; k++) {
        ax += shared_data[4 * k];
        ay += shared_data[4 * k + 1];
        az += shared_data[4 * k + 2];
    }

    vx += dt * ax;
    vy += dt * ay;
    vz += dt * az;

    new_vel[4 * i] = vx; new_vel[4 * i + 1] = vy; new_vel[4 * i + 2] = vz; new_vel[4 * i + 3] = 0.0f;
    new_pos[4 * i] = px + dt * vx; new_pos[4 * i + 1] = py + dt * vy;
    new_pos[4 * i + 2] = pz + dt * vz; new_pos[4 * i + 3] = mass;
}

void nbody(float *new_pos, float *new_vel, const float *pos, const float *vel,
           float dt, float eps2, int n) {
    dim3 blocks((n + BLOCK_SIZE - 1) / BLOCK_SIZE, (n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    dim3 threads(BLOCK_SIZE);
    nbody_kernel<<<blocks, threads, SHARED_SIZE>>>(new_pos, new_vel, pos, vel, dt, eps2, n);
    cudaDeviceSynchronize();
}
