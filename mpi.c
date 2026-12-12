#include <mpi.h>
#include "tridiag.h"

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int k, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &k);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    if (argc < 2) { if (k == 0) fprintf(stderr, "usage: mpiexec -n p %s n [reps]\n", argv[0]); MPI_Finalize(); return 2; }
    long n = atol(argv[1]);
    int reps = argc > 2 ? atoi(argv[2]) : 5;
    if (p > MAXP || n < 2L * p) {
        if (k == 0) fprintf(stderr, "need p <= %d and n >= 2p\n", MAXP);
        MPI_Finalize();
        return 2;
    }

    long lo, m;
    block_range(n, p, k, &lo, &m);
    double *buf = malloc(4 * m * sizeof *buf);
    double *a = buf, *b = buf + m, *c = buf + 2 * m, *d = buf + 3 * m;

    double mine[8];
    double all[MAXP][8];
    double y[MAXP];
    double best = 1e300, err = 0;

    for (int rep = 0; rep < reps; rep++) {
        gen_rows(lo, m, n, a, b, c, d);

        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();

        reduce_block(m, a, b, c, d);
        pack_interface(m, a, b, c, d, mine);

        MPI_Allgather(mine, 8, MPI_DOUBLE, all, 8, MPI_DOUBLE, MPI_COMM_WORLD);
        solve_interface(p, (const double (*)[8])all, y);

        reconstruct_block(m, a, b, c, d, k ? y[k - 1] : 0.0, y[k]);

        MPI_Barrier(MPI_COMM_WORLD);
        double t = MPI_Wtime() - t0;
        if (t < best) best = t;

        double e = max_error(lo, m, d);
        if (!(e < 1e300)) e = 1e300;
        if (e > err) err = e;
    }

    double tmax, emax;
    MPI_Reduce(&best, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&err,  &emax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    int bad = 0;
    if (k == 0) {                            
        print_result("mpi", n, p, tmax, emax);
        bad = !(emax < TOL);
    }
    free(buf);
    MPI_Finalize();
    return bad;
}
