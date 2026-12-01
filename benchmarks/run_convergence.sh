#!/usr/bin/env bash
# Convergence study: surrogate accuracy against the number of training waveforms.
#
# Usage: benchmarks/run_convergence.sh <experiment> <outdir> [jobs]
#   experiment  f0        q, e0 labelled at the starting frequency, anomaly fixed (old baseline, 2-D)
#               reference q, e, l measured at t_ref = -4000 M, anomaly free (3-D)
#               spin      as reference plus aligned spins chi1, chi2 in [-0.5, 0.5] (5-D)
#   Each training set is built with several surrogate variants (VARIANTS, "name:options;...").
#   BACKEND=toy runs the same study on the toy model (no TEOBResumS needed; no spins).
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
             LABELS=""; SIZES=${SIZES:-"64 128 256 512"}
             DEFAULT_VARIANTS="direct:" ;;
  reference) BOX="--bound q 1 3 --bound ecc 0 0.3 $ANOM --fix chi1 0 --fix chi2 0"
             LABELS="$REF"; SIZES=${SIZES:-"64 128 256 512"}
             DEFAULT_VARIANTS="direct:;circ:--decomposition circ_residual;circ-tuned:--decomposition circ_residual --tune-scales" ;;
  spin)      BOX="--bound q 1 3 --bound chi1 -0.5 0.5 --bound chi2 -0.5 0.5 --bound ecc 0 0.3 $ANOM"
             LABELS="$REF"; SIZES=${SIZES:-"256 512 1024 2048"}
             DEFAULT_VARIANTS="direct:;circ:--decomposition circ_residual;circ-eff:--decomposition circ_residual --spin-basis eff;circ-eff-tuned:--decomposition circ_residual --spin-basis eff --tune-scales" ;;
  *) echo "unknown experiment $EXP" >&2; exit 2 ;;
esac
VARIANTS=${VARIANTS:-$DEFAULT_VARIANTS}

mkdir -p "$OUT" "data/$EXP" "models/$EXP"
NTEST=${NTEST:-128}
echo "== $EXP: test set ($NTEST points)"
eccsur generate $COMMON $BOX $LABELS --n "$NTEST" --method uniform --seed 12345 \
  --circular-fraction 0 --out "data/$EXP/test.npz"

IFS=';' read -ra VARS <<< "$VARIANTS"
for N in $SIZES; do
  echo "== $EXP: N = $N"
  eccsur generate $COMMON $BOX $LABELS --n "$N" --corners --seed 1 --out "data/$EXP/train_$N.npz"
  for V in "${VARS[@]}"; do
    NAME=${V%%:*}; OPTS=${V#*:}
    if [ "$EXP" = f0 ]; then TAG=f0; else TAG="$EXP-$NAME"; fi
    eccsur build --train "data/$EXP/train_$N.npz" $OPTS --out "models/$EXP/${NAME}_$N.npz"
    eccsur validate --model "models/$EXP/${NAME}_$N.npz" --test "data/$EXP/test.npz" \
      --total-mass 60 120 --json "$OUT/${TAG}_N${N}.json" | grep -E "mismatch_white|single call"
  done
done
LAST=${SIZES##* }
for V in "${VARS[@]}"; do
  NAME=${V%%:*}
  eccsur validate --model "models/$EXP/${NAME}_$LAST.npz" --test "data/$EXP/test.npz" \
    --plot "$OUT/${EXP}-${NAME}_worst_N${LAST}.png" > /dev/null
done
