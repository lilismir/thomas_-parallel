#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include "tridiag.h"

static long   N;
static int    P;
static int    REPS;
static double *A, *B, *C, *D;

static _Alignas(64) double ROW[MAXP][8];
static double Y[MAXP];
static double ERR[MAXP * 8];
static double BEST = 1e300;

static pthread_barrier_t BAR;
static int CPU[CPU_SETSIZE], NCPU;

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static void read_allowed_cpus(void)
{
    cpu_set_t set;
    sched_getaffinity(0, sizeof set, &set);
    for (int c = 0; c < CPU_SETSIZE; c++)
        if (CPU_ISSET(c, &set)) CPU[NCPU++] = c;
}

static void pin_self(int k)
{
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(CPU[k % NCPU], &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
}

static void *worker(void *arg)
{
    int k = (int)(intptr_t)arg;
    pin_self(k);

    long lo, m;
    block_range(N, P, k, &lo, &m);
    double *a = A + lo, *b = B + lo, *c = C + lo, *d = D + lo;

    for (int rep = 0; rep < REPS; rep++) {
        gen_rows(lo, m, N, a, b, c, d);
        pthread_barrier_wait(&BAR);
        double t0 = (k == 0) ? now() : 0;

        reduce_block(m, a, b, c, d);
        pack_interface(m, a, b, c, d, ROW[k]);
        pthread_barrier_wait(&BAR);

        if (k == 0) solve_interface(P, (const double (*)[8])ROW, Y);
        pthread_barrier_wait(&BAR);

        reconstruct_block(m, a, b, c, d, k ? Y[k - 1] : 0.0, Y[k]);
        pthread_barrier_wait(&BAR);
        if (k == 0) { double t = now() - t0; if (t < BEST) BEST = t; }

        ERR[k * 8] = max_error(lo, m, d);
        pthread_barrier_wait(&BAR);
    }
    return NULL;
}

int main(int argc, char **argv)
{
    N = atol(argv[1]);
    P = atoi(argv[2]);
    REPS = argc > 3 ? atoi(argv[3]) : 5;
    if (P < 1 || P > MAXP || N < 2L * P) { fprintf(stderr, "need 1 <= p <= %d and n >= 2p\n", MAXP); return 2; }

    A = malloc(N * sizeof *A); B = malloc(N * sizeof *B);
    C = malloc(N * sizeof *C); D = malloc(N * sizeof *D);
    if (!A || !B || !C || !D) { fprintf(stderr, "out of memory\n"); return 3; }

    read_allowed_cpus();
    if (NCPU < P) fprintf(stderr, "warning: %d threads on %d allowed cores\n", P, NCPU);
    pthread_barrier_init(&BAR, NULL, P);

    pthread_t tid[MAXP];
    for (int k = 1; k < P; k++)
        if (pthread_create(&tid[k], NULL, worker, (void *)(intptr_t)k)) {
            perror("pthread_create"); return 4;
        }
    worker((void *)0);
    for (int k = 1; k < P; k++) pthread_join(tid[k], NULL);

    double err = 0;
    for (int k = 0; k < P; k++) if (!(ERR[k * 8] <= err)) err = ERR[k * 8];
    print_result("pthread", N, P, BEST, err);
    pthread_barrier_destroy(&BAR);
    return err < TOL ? 0 : 1;
}
