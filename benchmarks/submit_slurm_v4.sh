#!/usr/bin/env bash
#SBATCH --job-name=eccsur-v4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=12:00:00
#SBATCH --output=logs/eccsur_v4_%j.out

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

JOBS="${SLURM_CPUS_PER_TASK:-16}"
mkdir -p logs results/v4_wide results/v4_precessing_9d

# 1. Wide-box 5-D SEOBNRv5EHM surrogate (q <= 6, |chi| <= 0.8, e <= 0.4)
python benchmarks/train_wide_v4.py \
  --backend seobnr \
  --q-max 6.0 --chi-max 0.8 --ecc-max 0.40 --ecc-gen-max 0.60 \
  --n-base 3600 --rounds 3 --n-add 400 --n-test 160 \
  --jobs "$JOBS" \
  --out results/v4_wide

# 2. 9-D two-spin precessing TEOBResumS-Dali surrogate (e <= 0.25)
python benchmarks/train_precessing_9d.py \
  --two-spin \
  --q-max 4.0 --chi-max 0.6 --chi1p-max 0.6 --chi2p-max 0.6 --ecc-max 0.25 \
  --n-train 4000 --n-test 120 \
  --jobs "$JOBS" \
  --out results/v4_precessing_9d
