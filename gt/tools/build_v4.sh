#!/bin/zsh
# Build Fri Sep 25 v4 candidates (see LOG.md "Fri Sep 25 candidates").
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
b() { .venv/bin/python modeling/build_mix.py "$@" 2>&1 | grep -v Warn; }
b epidemic '{"gb":0.5,"gru":0.5}'                             # gb = v2 3-run params (epidemic_params.json)
b market '{"gru":1.0}'
b hospital_queue '{"fm_et":0.125,"fm_hgb":0.125,"gru":0.75}'
b traffic '{"fm_et":0.375,"gru":0.625}'
b power_grid '{"fm_et":0.125,"fm_hgb":0.375,"gru":0.5}'
b wildlife '{"fm_hgb":0.25,"gru":0.75}'
b social_contagion '{"gb":0.75,"gru":0.25}'
# supply_chain: exact v1 files
setopt nullglob; rm -f submission/supply_chain/*.py submission/supply_chain/*.joblib submission/supply_chain/*.json
for f in predict.py fmcore.py model.joblib; do git show v1:submission/supply_chain/$f > submission/supply_chain/$f; done
.venv/bin/python tools/validate.py
.venv/bin/python tools/package.py epidemic market hospital_queue traffic power_grid wildlife social_contagion supply_chain -o uploads/v4_8sys.zip
