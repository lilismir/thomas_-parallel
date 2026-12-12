#!/usr/bin/env python3
import sys
import numpy as np
from mpi4py import MPI

TOL = 1e-9
comm = MPI.COMM_WORLD
k = comm.Get_rank()
p = comm.Get_size()


def hash01(i, salt):
    with np.errstate(over="ignore"):
        z = i * np.uint64(4) + np.uint64(salt) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)


def x_true(i):
    return 1.0 + hash01(i, 3)


def gen_rows(lo, m, n):
    i = np.arange(lo, lo + m, dtype=np.uint64)
    a = hash01(i, 0) - 0.5
    c = hash01(i, 1) - 0.5
    if lo == 0:
        a[0] = 0.0
    if lo + m == n:
        c[-1] = 0.0
    b = 1.0 + np.abs(a) + np.abs(c) + hash01(i, 2)
    xl = np.zeros(m); xr = np.zeros(m)
    xt = x_true(i)
    xl[1:] = xt[:-1]; xr[:-1] = xt[1:]
    if lo > 0:
        xl[0] = x_true(np.array([lo - 1], dtype=np.uint64))[0]
    if lo + m < n:
        xr[-1] = x_true(np.array([lo + m], dtype=np.uint64))[0]
    d = a * xl + b * xt + c * xr
    return a.tolist(), b.tolist(), c.tolist(), d.tolist(), xt


def thomas(n, a, b, c, d):
    for i in range(1, n):
        w = a[i] / b[i - 1]
        b[i] -= w * c[i - 1]
        d[i] -= w * d[i - 1]
    d[n - 1] /= b[n - 1]
    for i in range(n - 2, -1, -1):
        d[i] = (d[i] - c[i] * d[i + 1]) / b[i]


def reduce_block(m, a, b, c, d):
    for i in range(1, m):
        w = a[i] / b[i - 1]
        a[i] = -w * a[i - 1]
        b[i] -= w * c[i - 1]
        d[i] -= w * d[i - 1]
    for i in range(m - 3, -1, -1):
        w = c[i] / b[i + 1]
        c[i] = -w * c[i + 1]
        a[i] -= w * a[i + 1]
        d[i] -= w * d[i + 1]


def solve_interface(p, rows):
    r = rows.reshape(p, 8)
    ia = r[:, 4].tolist(); ib = r[:, 5].tolist(); ic = r[:, 6].tolist(); y = r[:, 7].tolist()
    for j in range(p - 1):
        f = r[j + 1]
        w = ic[j] / f[1]
        ib[j] -= w * f[0]
        ic[j] = -w * f[2]
        y[j] -= w * f[3]
    thomas(p, ia, ib, ic, y)
    return y


def reconstruct_block(m, a, b, c, d, y_prev, y_self):
    for i in range(m - 1):
        d[i] = (d[i] - a[i] * y_prev - c[i] * y_self) / b[i]
    d[m - 1] = y_self


def main():
    n = int(sys.argv[1])
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    if n < 2 * p:
        if k == 0:
            print("need n >= 2p", file=sys.stderr)
        return 2

    base, rem = divmod(n, p)
    m = base + (1 if k < rem else 0)
    lo = k * base + min(k, rem)

    mine = np.empty(8)
    gathered = np.empty(8 * p)
    best, err = float("inf"), 0.0

    for _ in range(reps):
        a, b, c, d, xt = gen_rows(lo, m, n)

        comm.Barrier()
        t0 = MPI.Wtime()

        reduce_block(m, a, b, c, d)
        mine[:] = (a[0], b[0], c[0], d[0], a[-1], b[-1], c[-1], d[-1])

        comm.Allgather(mine, gathered)
        y = solve_interface(p, gathered)

        reconstruct_block(m, a, b, c, d, y[k - 1] if k else 0.0, y[k])

        comm.Barrier()
        best = min(best, MPI.Wtime() - t0)

        e = float(np.max(np.abs(np.array(d) - xt)))
        err = max(err, e if e == e else 1e300)

    tmax = comm.reduce(best, op=MPI.MAX, root=0)
    emax = comm.reduce(err, op=MPI.MAX, root=0)
    if k == 0:
        ok = emax < TOL
        print(f"RESULT impl=mpipy n={n} p={p} time={tmax:.6e} err={emax:.3e} ok={int(ok)}")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
