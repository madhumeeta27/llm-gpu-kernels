/* Serial reference. a[i] = b[i] + s * c[i]. */
void triad(float *a, const float *b, const float *c, float s, int n)
{
    for (int i = 0; i < n; i++)
        a[i] = b[i] + s * c[i];
}
