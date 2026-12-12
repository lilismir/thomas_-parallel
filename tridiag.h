#ifndef TRIDIAG_H
#define TRIDIAG_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define MAXP 1024
#define TOL  1e-9

static inline double hash01(uint64_t i, uint64_t salt)
{
    uint64_t z = i * 4 + salt + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}

static inline double x_true(long i) { return 1.0 + hash01((uint64_t)i, 3); }

static inline void gen_rows(long lo, long m, long n,
                            double *a, double *b, double *c, double *d)
{
    for (long j = 0; j < m; j++) {
        long i = lo + j;
        double ai = (i == 0)     ? 0.0 : hash01((uint64_t)i, 0) - 0.5;
        double ci = (i == n - 1) ? 0.0 : hash01((uint64_t)i, 1) - 0.5;
        double bi = 1.0 + fabs(ai) + fabs(ci) + hash01((uint64_t)i, 2);
        double xl = (i == 0)     ? 0.0 : x_true(i - 1);
        double xr = (i == n - 1) ? 0.0 : x_true(i + 1);
        a[j] = ai; b[j] = bi; c[j] = ci;
        d[j] = ai * xl + bi * x_true(i) + ci * xr;
    }
}

static inline double max_error(long lo, long m, const double *x)
{
    double e = 0.0;
    for (long j = 0; j < m; j++) {
        double t = fabs(x[j] - x_true(lo + j));
        if (!(t <= e)) e = t;
    }
    return e;
}

static inline void thomas(long n, const double *a, double *b, double *c, double *d)
{
    for (long i = 1; i < n; i++) {
        double w = a[i] / b[i - 1];
        b[i] -= w * c[i - 1];
        d[i] -= w * d[i - 1];
    }
    d[n - 1] /= b[n - 1];
    for (long i = n - 2; i >= 0; i--)
        d[i] = (d[i] - c[i] * d[i + 1]) / b[i];
}

static inline void block_range(long n, int p, int k, long *lo, long *m)
{
    long base = n / p, rem = n % p;
    *m  = base + (k < rem ? 1 : 0);
    *lo = k * base + (k < rem ? k : rem);
}

static inline void reduce_block(long m, double *a, double *b, double *c, double *d)
{
    for (long i = 1; i < m; i++) {
        double w = a[i] / b[i - 1];
        a[i] = -w * a[i - 1];
        b[i] -= w * c[i - 1];
        d[i] -= w * d[i - 1];
    }
    for (long i = m - 3; i >= 0; i--) {
        double w = c[i] / b[i + 1];
        c[i]  = -w * c[i + 1];
        a[i] -= w * a[i + 1];
        d[i] -= w * d[i + 1];
    }
}

static inline void pack_interface(long m, const double *a, const double *b,
                                  const double *c, const double *d, double *row8)
{
    row8[0] = a[0];     row8[1] = b[0];     row8[2] = c[0];     row8[3] = d[0];
    row8[4] = a[m - 1]; row8[5] = b[m - 1]; row8[6] = c[m - 1]; row8[7] = d[m - 1];
}

static inline void solve_interface(int p, const double (*row)[8], double *y)
{
    double ia[MAXP], ib[MAXP], ic[MAXP];
    for (int k = 0; k < p; k++) {
        ia[k] = row[k][4]; ib[k] = row[k][5]; ic[k] = row[k][6]; y[k] = row[k][7];
        if (k < p - 1) {
            const double *F = row[k + 1];
            double w = ic[k] / F[1];
            ib[k] -= w * F[0];
            ic[k]  = -w * F[2];
            y[k]  -= w * F[3];
        }
    }
    thomas(p, ia, ib, ic, y);
}

static inline void reconstruct_block(long m, const double *a, const double *b,
                                     const double *c, double *d,
                                     double y_prev, double y_self)
{
    for (long i = 0; i < m - 1; i++)
        d[i] = (d[i] - a[i] * y_prev - c[i] * y_self) / b[i];
    d[m - 1] = y_self;
}

static inline void print_result(const char *impl, long n, int p, double t, double err)
{
    printf("RESULT impl=%s n=%ld p=%d time=%.6e err=%.3e ok=%d\n",
           impl, n, p, t, err, err < TOL ? 1 : 0);
}

#endif
