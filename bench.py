#!/usr/bin/env python3

import argparse, csv, os, shlex, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, "build")


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith("RESULT "):
            return dict(kv.split("=", 1) for kv in line.split()[1:])
    sys.stderr.write(f"no RESULT from {' '.join(cmd)} (exit {r.returncode})\n{r.stdout}{r.stderr}\n")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["threads", "mpi"], required=True)
    ap.add_argument("--procs", required=True, help="comma list of p, e.g. 1,2,4,8")
    ap.add_argument("--sizes", required=True, help="comma list of n for the C programs")
    ap.add_argument("--py-sizes", default="", help="comma list of n for mpi.py (kind=mpi)")
    ap.add_argument("--reps", type=int, default=5, help="repetitions inside a program; best time is kept")
    ap.add_argument("--mpirun", default="mpiexec -n {p} --bind-to core --map-by core",
                    help="launcher template, {p} = number of ranks")
    ap.add_argument("--out", default=None, help="CSV file (default results/<kind>.csv)")
    args = ap.parse_args()

    procs = [int(x) for x in args.procs.split(",")]
    sizes = [int(x) for x in args.sizes.split(",")]
    py_sizes = [int(x) for x in args.py_sizes.split(",") if x]
    out = args.out or os.path.join(HERE, "results", f"{args.kind}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    reps = str(args.reps)

    jobs = []
    if args.kind == "threads":
        jobs.append(("pthread", sizes, lambda n, p: [f"{BIN}/pthread", str(n), str(p), reps]))
        jobs.append(("openmp",  sizes, lambda n, p: [f"{BIN}/openmp",  str(n), str(p), reps]))
    else:
        mr = lambda p: shlex.split(args.mpirun.format(p=p))
        jobs.append(("mpi",   sizes,    lambda n, p: mr(p) + [f"{BIN}/mpi", str(n), reps]))
        jobs.append(("mpipy", py_sizes, lambda n, p: mr(p) + [sys.executable, f"{HERE}/mpi.py", str(n), reps]))

    rows, failed = [], 0
    ref = {}
    for n in sorted({n for _, ns, _ in jobs for n in ns}):
        if n in sizes:
            r = run([f"{BIN}/thomas", str(n), reps])
            if r:
                ref[("c", n)] = float(r["time"])
                rows.append(dict(impl="thomas", n=n, p=1, time=r["time"], err=r["err"], ok=r["ok"], speedup=1.0, eff=1.0))
                failed += r["ok"] != "1"

    for impl, ns, build in jobs:
        for n in ns:
            for p in procs:
                if n < 2 * p:
                    continue                        
                r = run(build(n, p))
                if not r:
                    failed += 1
                    continue
                t = float(r["time"])
                if impl == "mpipy" and p == 1:
                    ref[("py", n)] = t
                base = ref.get(("py", n) if impl == "mpipy" else ("c", n))
                sp = base / t if base else float("nan")
                rows.append(dict(impl=impl, n=n, p=p, time=r["time"], err=r["err"], ok=r["ok"], speedup=round(sp, 3), eff=round(sp / p, 3)))
                failed += r["ok"] != "1"
                print(f"{impl:8s} n={n:<10d} p={p:<4d} t={t:.4e}s  speedup={sp:6.2f}  eff={sp/p:5.2f}  ok={r['ok']}", flush=True)

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["impl", "n", "p", "time", "err", "ok", "speedup", "eff"])
        w.writeheader(); w.writerows(rows)
    print(f"wrote {out}; {failed} failed run(s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
