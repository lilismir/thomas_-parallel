#!/bin/bash
#SBATCH --job-name=tridiag-threads
#SBATCH --partition=cascade
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --hint=nomultithread
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=results/%x-%j.out

module load compiler/gcc/11.2.0
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p results

export OMP_PLACES=cores
export OMP_PROC_BIND=close

make threads

python3 bench.py --kind threads \
    --procs 1,2,4,8,12,16,24,32,40,48 \
    --sizes 1000000,10000000 \
    --reps 3 \
    --out results/threads.csv
