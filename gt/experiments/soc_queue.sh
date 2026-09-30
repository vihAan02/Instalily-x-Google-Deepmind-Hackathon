#!/bin/bash
# usage: soc_queue.sh "CORE|tag|fix" ...   sequential soc4 both runs (each uses all 11 CPUs)
cd "$(dirname "$0")/.."
for cfg in "$@"; do
  IFS='|' read -r core tag fix <<< "$cfg"
  .venv/bin/python experiments/soc4.py both --core "$core" --starts ${STARTS:-6} --nfev ${NFEV:-500} \
     --jitter ${JIT:-0.25} --fix "$fix" --tag "$tag" > "logs/soc4_$tag.log" 2>&1
  echo "== $tag [$fix]"; grep -E "IN-SAMPLE|LORO" "logs/soc4_$tag.log"
done
