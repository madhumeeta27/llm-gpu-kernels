/* Serial reference. Accumulates in double so it is accurate. */
void dot(float *result, const float *x, const float *y, int n)
{
    double sum = 0.0;
    for (int i = 0; i < n; i++)
        sum += (double)x[i] * (double)y[i];
    result[0] = (float)sum;
}
