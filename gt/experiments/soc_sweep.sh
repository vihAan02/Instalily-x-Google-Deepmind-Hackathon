#!/bin/bash
# usage: experiments/soc_sweep.sh CORE "tag1|fix1" "tag2|fix2" ...   (in-sample + LORO per config, summary at the end)
core=$1; shift
cd "$(dirname "$0")/.."
source .venv/bin/activate
for cfg in "$@"; do
  tag="${cfg%%|*}"; fix="${cfg#*|}"
  python experiments/soc4.py both --core "$core" --starts ${STARTS:-4} --nfev ${NFEV:-500} --jitter ${JIT:-0.25} --fix "$fix" --tag "$tag" $EXTRA > "logs/soc4_$tag.log" 2>&1
  echo "== $tag [$fix]"; grep -E "IN-SAMPLE|LORO" "logs/soc4_$tag.log"
done
