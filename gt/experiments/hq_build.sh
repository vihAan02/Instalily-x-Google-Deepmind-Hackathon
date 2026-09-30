#!/bin/sh
# Build a hospital_queue candidate from a grey-box core + the existing 4-run trees/GRU mix.
#   sh experiments/hq_build.sh <core_module> <w_gb> <tag> [<fit_runs>]
# e.g. sh experiments/hq_build.sh hospital_queue_core_v3_h 0.85 v24h_hq_v3h_b85 12345
# The gb params are fitted on <fit_runs> (default 12345, matching v15: adding run 006 cost -0.009 publicly on Sun).
# build_mix copies modeling/greybox/<base core>.py into the folder, and the variant modules are thin PARAMS
# filters over a self-contained base, so the candidate is built with the BASE core name plus the variant's params
# (PARAMS only matters for fitting; prediction uses the params json, and g(P,k,default) handles missing keys).
set -e
CORE=$1; WGB=$2; TAG=$3; RUNS=${4:-12345}
BASE=$(echo "$CORE" | sed -E 's/_(h|hr|fh|fr|c_h|c_hr|L_h)$//')
PARAMS=modeling/greybox/hospital_queue_params_${CORE}_r${RUNS}.json
WFM=$(.venv/bin/python -c "print(round((1-$WGB)*0.25,6))")
WGRU=$(.venv/bin/python -c "print(round((1-$WGB)*0.75,6))")
echo "== fit $CORE on runs $RUNS -> $PARAMS"
.venv/bin/python -u experiments/hq_gb_eval.py "$CORE" --mode fit --starts 4 --max_nfev 220 --refine 300 \
  --tag "_r${RUNS}" --warm modeling/greybox/hospital_queue_params_v3_warm.json --save "$PARAMS" \
  --runsel "$RUNS"
echo "== build candidates/$TAG (gb $WGB + fm_et $WFM + gru $WGRU, base core $BASE)"
.venv/bin/python modeling/build_mix.py hospital_queue \
  "{\"gb\": $WGB, \"fm_et\": $WFM, \"gru\": $WGRU}" "$PARAMS" \
  --runs 1234 --gb-core "$BASE" --root "candidates/$TAG"
echo "== validate"
.venv/bin/python tools/validate.py hospital_queue --root "candidates/$TAG"
