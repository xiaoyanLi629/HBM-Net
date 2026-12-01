# ADNI1 (628 subjects after QC, one screening scan each): frozen HBM-Net v3 + all baselines, hyper-parameters carried over
# unchanged from OASIS. Repeated nested CV: 2 partitions x 5 folds x 2 seeds = 20 runs per configuration (4 predictions per subject).
# Job order: primary comparison first (cvseed 99), so partial results are usable.
cd "$(dirname "$0")"
V=../jobs/r1adni_jobs_v3.txt; B=../jobs/r1adni_jobs_baselines.txt; : > $V; : > $B
for c in 99 11; do for s in 0 1; do for f in 0 1 2 3 4; do
 T="--cvseed $c --fold $f --seed $s --clin_lr 1e-2"
 for cfg in "--streams cnn+roi --clin demo" "--streams cnn+roi --clin demo_mmse" "--streams cnn --clin demo" "--streams roi --clin demo" "--streams cnn+roi --clin none" "--streams cnn+roi --clin demo --stage_enc 0" "--streams cnn+roi --clin demo --hier 0" \
   "--streams cnn+roi --clin demo --stages 1" "--streams cnn+roi --clin demo --stages 2" "--streams cnn+roi --clin demo --stages 3" "--streams cnn+roi --clin demo --stages 12" "--streams cnn+roi --clin demo --stages 23" \
   "--streams cnn --clin demo_mmse" "--streams roi --clin demo_mmse" "--streams cnn+roi --clin mmse"; do echo "$cfg $T" >> $V; done
 T="--cvseed $c --fold $f --seed $s"
 for m in clip_fusion blip_fusion flamingo_style; do for cl in demo demo_mmse; do echo "--model $m --lr 1e-4 --clin $cl $T" >> $B; done; done
 echo "--model efficientnetv2_s --lr 1e-4 $T" >> $B; echo "--model maxvit_tiny --lr 1e-4 $T" >> $B; echo "--model transunet --lr 1e-4 $T" >> $B
 echo "--model swin_base --lr 3e-5 $T" >> $B; echo "--model deit3_base --lr 3e-5 $T" >> $B
 echo "--model convnext_tiny --lr 1e-5 $T" >> $B; echo "--model vit_base --lr 1e-5 $T" >> $B; echo "--model medvit --lr 1e-5 $T" >> $B
done; done; done; wc -l $V $B | head -2
cat > pargrid_g.sh <<'XX'
#!/bin/bash
# resumable job runner: pargrid_g.sh <script.py> <jobs.txt> <workers> "<gpu ids>"
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 PY=$1 GPUS="$4"
for pass in 1 2; do
cat -n $2 | xargs -P ${3:-12} -L 1 bash -c 'G=($GPUS); n=$0; CUDA_VISIBLE_DEVICES=${G[$((n % ${#G[@]}))]} python $PY "$@" 2>&1 | grep "\[dev\|Error"'
done
echo ALLPASSES_DONE
XX
export OASIS_CACHE=${HBMNET_SCRATCH:-../scratch}/adni_cache_final
tmux new-session -d -s adnirun "export OASIS_CACHE=$OASIS_CACHE; export R1_OUT=r1_adni_v3; bash pargrid_g.sh r1_oasis_v3.py $V ${1:-12} '${2:-0 2 3}' 2>&1 | tee ../results/r1adni_v3.log; export R1_OUT=r1_adni_bl; bash pargrid_g.sh r1_oasis.py $B ${3:-9} '${2:-0 2 3}' 2>&1 | tee ../results/r1adni_bl.log; export R1_OUT=r1_adni_v3; bash pargrid_g.sh r1_oasis_v3.py $V 8 '${2:-0 2 3}' 2>&1 | tee -a ../results/r1adni_v3.log; echo ADNI_ALL_DONE >> ../results/r1adni_bl.log" </dev/null >/dev/null 2>&1; tmux ls | grep adnirun
