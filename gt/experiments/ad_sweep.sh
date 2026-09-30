#!/bin/bash
# usage: experiments/ad_sweep.sh CORE "tag|weighting|extra args" ...   (sequential; each run uses <=5 workers)
core=$1; shift
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
for cfg in "$@"; do
  IFS='|' read -r tag w extra <<< "$cfg"
  .venv/bin/python experiments/ad_lab.py fit --tag "$tag" --core "$core" --weighting "$w" $extra > "logs/ad_lab_$tag.log" 2>&1
  grep -E "loro  all|h200  all" "logs/ad_lab_$tag.log"
done
