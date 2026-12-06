/* Expert OpenACC version. Arrays are already present on the device. */
void triad(float *restrict a, const float *restrict b, const float *restrict c,
           float s, int n)
{
#pragma acc parallel loop gang vector vector_length(256) present(a[0:n], b[0:n], c[0:n])
    for (int i = 0; i < n; i++)
        a[i] = b[i] + s * c[i];
}
