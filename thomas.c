#define _POSIX_C_SOURCE 200809L
#include "tridiag.h"

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

int main(int argc, char **argv)
{
    long n = atol(argv[1]);
    int reps = argc > 2 ? atoi(argv[2]) : 5;

    double *a = malloc(n * sizeof *a), *b = malloc(n * sizeof *b);
    double *c = malloc(n * sizeof *c), *d = malloc(n * sizeof *d);
    if (!a || !b || !c || !d) { fprintf(stderr, "out of memory\n"); return 3; }

    double best = 1e300, err = 0;
    for (int r = 0; r < reps; r++) {
        gen_rows(0, n, n, a, b, c, d);    
        double t0 = now();
        thomas(n, a, b, c, d);
        double t = now() - t0;
        if (t < best) best = t;
        err = max_error(0, n, d);
    }
    print_result("thomas", n, 1, best, err);
    return err < TOL ? 0 : 1;
}
