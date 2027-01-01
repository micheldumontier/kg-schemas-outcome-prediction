#!/usr/bin/env bash
# Run only inside the approved MIMIC-IV environment. No patient-level outputs.
# VARIANTS selects graphs, so each can run as its own process, e.g. VARIANTS=sphn_ts:3 (finished folds are skipped).
set -euo pipefail
cd "$(dirname "$0")/../.."
G=${G:-$HOME/mimic-iv/derived/graphs_L24}
RES=${RES:-$HOME/mimic-iv/derived/inductive/results}
PY=${PY:-python}
EPOCHS=${EPOCHS:-2000}
RUN_FOLDS=${RUN_FOLDS:-10}
SEED=${SEED:-0}
VARIANTS=${VARIANTS:-sphn_ts:3 caresm_ts:4 caresm_comp:3}
DEVICE=${DEVICE:-cuda}
for spec in $VARIANTS; do
    graph=${spec%:*}; layers=${spec#*:}
    "$PY" repro/run_inductive.py --prefix "$G/$graph" --outcomes "$G/outcomes.joblib" \
       --run "MIMIC24s${SEED}_${graph}_inductive_e${EPOCHS}" --layers "$layers" --epochs "$EPOCHS" \
       --device "$DEVICE" --seed "$SEED" --run_folds "$RUN_FOLDS" --results_dir "$RES"
done
