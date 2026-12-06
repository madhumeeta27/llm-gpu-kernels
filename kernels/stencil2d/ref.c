/* Serial reference: one 5-point Jacobi sweep, boundary copied. */
void stencil2d(float *out, const float *inp, int nx, int ny)
{
    for (int i = 0; i < ny; i++)
        for (int j = 0; j < nx; j++) {
            int k = i * nx + j;
            if (i == 0 || j == 0 || i == ny - 1 || j == nx - 1)
                out[k] = inp[k];
            else
                out[k] = 0.25f * (inp[k - nx] + inp[k + nx] + inp[k - 1] + inp[k + 1]);
        }
}
