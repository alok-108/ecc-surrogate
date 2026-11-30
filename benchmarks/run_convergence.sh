#!/usr/bin/env bash
# Convergence study: surrogate accuracy against the number of training waveforms.
#
# Usage: benchmarks/run_convergence.sh <experiment> <outdir> [jobs]
#   experiment  f0        q, e0 labelled at the starting frequency, anomaly fixed (old baseline, 2-D)
#               reference q, e, l measured at t_ref = -4000 M, anomaly free (3-D)
#               spin      as reference plus aligned spins chi1, chi2 in [-0.5, 0.5] (5-D)
#   BACKEND=toy runs the same study on the toy model (no TEOBResumS needed).
set -euo pipefail

EXP=${1:?experiment}
OUT=${2:?output directory}
JOBS=${3:-2}
BACKEND=${BACKEND:-teob}
T_END=50
[ "$BACKEND" = toy ] && T_END=0

COMMON="--backend $BACKEND --f0 0.004 --t-start -4000 --t-end $T_END --dt 1 --jobs $JOBS --skip-ecc-check"
ANOM="--bound anomaly 0 6.283185307179586 --periodic anomaly"
REF="--reference-time -4000 --ecc-max 0.2"
case "$EXP" in
  f0)        BOX="--bound q 1 3 --bound ecc 0 0.2 --fix chi1 0 --fix chi2 0 --fix anomaly 3.141592653589793"
             LABELS=""; SIZES=${SIZES:-"64 128 256 512"} ;;
  reference) BOX="--bound q 1 3 --bound ecc 0 0.3 $ANOM --fix chi1 0 --fix chi2 0"
             LABELS="$REF"; SIZES=${SIZES:-"64 128 256 512"} ;;
  spin)      BOX="--bound q 1 3 --bound chi1 -0.5 0.5 --bound chi2 -0.5 0.5 --bound ecc 0 0.3 $ANOM"
             LABELS="$REF"; SIZES=${SIZES:-"256 512 1024 2048"} ;;
  *) echo "unknown experiment $EXP" >&2; exit 2 ;;
esac

mkdir -p "$OUT" "data/$EXP" "models/$EXP"
NTEST=${NTEST:-128}
echo "== $EXP: test set ($NTEST points)"
eccsur generate $COMMON $BOX $LABELS --n "$NTEST" --method uniform --seed 12345 \
  --circular-fraction 0 --out "data/$EXP/test.npz"

for N in $SIZES; do
  echo "== $EXP: N = $N"
  eccsur generate $COMMON $BOX $LABELS --n "$N" --corners --seed 1 --out "data/$EXP/train_$N.npz"
  eccsur build --train "data/$EXP/train_$N.npz" --out "models/$EXP/sur_$N.npz"
  eccsur validate --model "models/$EXP/sur_$N.npz" --test "data/$EXP/test.npz" \
    --total-mass 60 120 --json "$OUT/${EXP}_N${N}.json"
done
LAST=${SIZES##* }
eccsur validate --model "models/$EXP/sur_$LAST.npz" --test "data/$EXP/test.npz" \
  --plot "$OUT/${EXP}_worst_N${LAST}.png" > /dev/null
