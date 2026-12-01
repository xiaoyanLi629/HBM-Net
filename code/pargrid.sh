#!/bin/bash
# generic resumable job runner for pargrid.sh <script.py> <jobs.txt> [workers]
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 PY=$1
for pass in 1 2; do
cat -n $2 | xargs -P ${3:-12} -L 1 bash -c 'G=(0 2 3); n=$0; CUDA_VISIBLE_DEVICES=${G[$((n % 3))]} python $PY "$@" 2>&1 | grep "\[dev\|Error"'
done
echo ALLPASSES_DONE
