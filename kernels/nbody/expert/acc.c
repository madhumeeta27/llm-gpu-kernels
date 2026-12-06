/* Expert OpenACC version: outer loop over bodies on gangs and vector lanes,
 * inner loop sequential per thread (each lane owns one body). */
#include <math.h>

void nbody(float *restrict new_pos, float *restrict new_vel, const float *restrict pos,
           const float *restrict vel, float dt, float eps2, int n)
{
#pragma acc parallel loop gang vector vector_length(128) \
    present(new_pos[0:4*n], new_vel[0:4*n], pos[0:4*n], vel[0:4*n])
    for (int i = 0; i < n; i++) {
        float px = pos[4 * i], py = pos[4 * i + 1], pz = pos[4 * i + 2];
        float ax = 0.0f, ay = 0.0f, az = 0.0f;
#pragma acc loop seq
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
}
