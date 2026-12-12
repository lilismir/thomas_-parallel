#include <omp.h>
#include "tridiag.h"

static _Alignas(64) double ROW[MAXP][8];
static double Y[MAXP];

int main(int argc, char **argv)
{
    long n = atol(argv[1]);
    int  p = atoi(argv[2]);
    int  reps = argc > 3 ? atoi(argv[3]) : 5;
    if (p < 1 || p > MAXP || n < 2L * p) { fprintf(stderr, "need 1 <= p <= %d and n >= 2p\n", MAXP); return 2; }

    double *A = malloc(n * sizeof *A), *B = malloc(n * sizeof *B);
    double *C = malloc(n * sizeof *C), *D = malloc(n * sizeof *D);
    if (!A || !B || !C || !D) { fprintf(stderr, "out of memory\n"); return 3; }

    double best = 1e300, t0 = 0, err = 0;
    int team_ok = 1;

    #pragma omp parallel num_threads(p) reduction(max:err)
    {
        int k = omp_get_thread_num();
        if (k == 0 && omp_get_num_threads() != p) team_ok = 0;

        long lo, m;
        block_range(n, p, k, &lo, &m);
        double *a = A + lo, *b = B + lo, *c = C + lo, *d = D + lo;

        for (int rep = 0; rep < reps; rep++) {
            gen_rows(lo, m, n, a, b, c, d);

            #pragma omp barrier
            #pragma omp master
            t0 = omp_get_wtime();

            reduce_block(m, a, b, c, d);
            pack_interface(m, a, b, c, d, ROW[k]);

            #pragma omp barrier

            #pragma omp single
            solve_interface(p, (const double (*)[8])ROW, Y);

            reconstruct_block(m, a, b, c, d, k ? Y[k - 1] : 0.0, Y[k]);

            #pragma omp barrier
            #pragma omp master
            { double t = omp_get_wtime() - t0; if (t < best) best = t; }

            double e = max_error(lo, m, d);
            if (!(e < 1e300)) e = 1e300;
            if (e > err) err = e;
            #pragma omp barrier
        }
    }                                       
    if (!team_ok) { fprintf(stderr, "OpenMP gave fewer than %d threads\n", p); return 4; }
    print_result("openmp", n, p, best, err);
    return err < TOL ? 0 : 1;
}
