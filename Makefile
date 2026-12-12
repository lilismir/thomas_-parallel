CC      = gcc
MPICC   = mpicc
CFLAGS  = -O2 -Wall -Wextra -std=gnu11
LDLIBS  = -lm

all: threads mpi

threads: build/thomas build/pthread build/openmp
mpi:     build/thomas build/mpi

build/thomas:  thomas.c tridiag.h
	@mkdir -p build
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)
build/pthread: pthread.c tridiag.h
	@mkdir -p build
	$(CC) $(CFLAGS) -pthread $< -o $@ $(LDLIBS)
build/openmp:  openmp.c tridiag.h
	@mkdir -p build
	$(CC) $(CFLAGS) -fopenmp $< -o $@ $(LDLIBS)
build/mpi:     mpi.c tridiag.h
	@mkdir -p build
	$(MPICC) $(CFLAGS) $< -o $@ $(LDLIBS)

test: threads
	python3 bench.py --kind threads --procs 1,2,3,4,7 --sizes 8,14,15,1000,100003 --reps 1 --out results/test.csv

clean:
	rm -rf build

.PHONY: all threads mpi test clean
