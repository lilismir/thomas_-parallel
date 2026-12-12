#!/bin/bash
#SBATCH --job-name=tridiag-mpi
#SBATCH --partition=cascade
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=28
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --exclusive
#SBATCH --time=00:40:00
#SBATCH --output=results/%x-%j.out

module load compiler/gcc/11.2.0
module load mpi/openmpi/4.1.6/gcc/11
module load python/3.10.20
source "${VENV:-/home/ipmmstudy1/tm3u14/tridiagonal/.venv}/bin/activate"

cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p results
make mpi

python3 bench.py --kind mpi \
    --procs 1,2,4,8,16,28,56,84,112 \
    --sizes 1000000,10000000 \
    --py-sizes 1000000 \
    --reps 3 \
    --mpirun "mpiexec -n {p} --map-by ppr:28:node --bind-to core" \
    --out results/mpi-cascade.csv