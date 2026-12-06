/* Expert OpenACC version: collapse the 2D loop so the compiler maps
 * columns to vector lanes (coalesced) and rows to gangs. */
void stencil2d(float *restrict out, const float *restrict inp, int nx, int ny)
{
#pragma acc parallel loop gang present(out[0:nx*ny], inp[0:nx*ny])
    for (int i = 0; i < ny; i++) {
#pragma acc loop vector
        for (int j = 0; j < nx; j++) {
            int k = i * nx + j;
            if (i == 0 || j == 0 || i == ny - 1 || j == nx - 1)
                out[k] = inp[k];
            else
                out[k] = 0.25f * (inp[k - nx] + inp[k + nx] + inp[k - 1] + inp[k + 1]);
        }
    }
}
