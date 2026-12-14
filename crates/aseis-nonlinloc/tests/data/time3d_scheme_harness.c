/* Test harness for the original Time_3d (vendor/nonlinloc/src/Time_3d_NLL.c)
 * in its multiple-source mode: the time field is pre-set from t0.bin and the
 * finite differences start from its smallest time, without the exact
 * initialization around a point source. Compiled by tests/plfd.rs as
 * Grid2Time is, with float grids (GRID_FLOAT_TYPE float; double with
 * -DGRID_FLOAT_TYPE_DOUBLE).
 *
 * usage: harness nx ny nz hs.bin t.bin t0.bin (float64 files, x-major; the
 * values are converted to GRID_FLOAT_TYPE and back) */
#include <stdio.h>
#include <stdlib.h>

#ifdef GRID_FLOAT_TYPE_DOUBLE
typedef double real;
#else
typedef float real;
#endif

int time_3d(real *HS, real *T, int NX, int NY, int NZ, real XS, real YS, real ZS,
            real HS_EPS_INIT, int MSG);

static int read_all(const char *path, real *buf, size_t n) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    size_t got = 0;
    double v;
    while (got < n && fread(&v, sizeof v, 1, f) == 1) buf[got++] = (real)v;
    fclose(f);
    return got == n;
}

int main(int argc, char **argv) {
    if (argc != 7) return 1;
    int nx = atoi(argv[1]), ny = atoi(argv[2]), nz = atoi(argv[3]);
    size_t n = (size_t)nx * ny * nz;
    real *hs = malloc(n * sizeof(real)), *t = malloc(n * sizeof(real));
    if (!hs || !t || !read_all(argv[4], hs, n) || !read_all(argv[6], t, n)) return 2;
    /* a source outside the grid selects the multiple-source mode */
    int st = time_3d(hs, t, nx, ny, nz, -1.0, -1.0, -1.0, 1e-3, 0);
    FILE *f = fopen(argv[5], "wb");
    if (!f) return 3;
    for (size_t i = 0; i < n; i++) {
        double v = t[i];
        if (fwrite(&v, sizeof v, 1, f) != 1) return 3;
    }
    fclose(f);
    return st;
}
