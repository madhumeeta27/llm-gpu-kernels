/* Expert OpenACC version: a reduction clause lets the compiler build the tree. */
void dot(float *restrict result, const float *restrict x, const float *restrict y, int n)
{
    float sum = 0.0f;
#pragma acc parallel loop gang vector vector_length(256) reduction(+:sum) present(x[0:n], y[0:n])
    for (int i = 0; i < n; i++)
        sum += x[i] * y[i];
#pragma acc serial present(result[0:1])
    result[0] = sum;
}
