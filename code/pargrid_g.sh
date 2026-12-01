#!/bin/bash
# resumable job runner: pargrid_g.sh <script.py> <jobs.txt> <workers> "<gpu ids>"
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 PY=$1 GPUS="$4"
for pass in 1 2; do
cat -n $2 | xargs -P ${3:-12} -L 1 bash -c 'G=($GPUS); n=$0; CUDA_VISIBLE_DEVICES=${G[$((n % ${#G[@]}))]} python $PY "$@" 2>&1 | grep "\[dev\|Error"'
done
echo ALLPASSES_DONE
