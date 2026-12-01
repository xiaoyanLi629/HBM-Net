# FINAL evaluation: repeated nested CV, 5 partitions x 5 folds x 2 seeds = 50 runs per configuration.
cd "$(dirname "$0")"
V=../jobs/r1f2_jobs_v3.txt; B=../jobs/r1f2_jobs_baselines.txt; : > $V; : > $B
for c in 99 11 22 33 44; do for s in 0 1; do for f in 0 1 2 3 4; do
 T="--cvseed $c --fold $f --seed $s --clin_lr 1e-2"
 for cfg in "--streams cnn+roi --clin demo" "--streams cnn --clin demo" "--streams roi --clin demo" "--streams cnn+roi --clin none" "--streams cnn+roi --clin demo --stage_enc 0" "--streams cnn+roi --clin demo --hier 0" \
   "--streams cnn+roi --clin demo --stages 1" "--streams cnn+roi --clin demo --stages 2" "--streams cnn+roi --clin demo --stages 3" "--streams cnn+roi --clin demo --stages 12" "--streams cnn+roi --clin demo --stages 23" \
   "--streams cnn+roi --clin demo_mmse" "--streams cnn --clin demo_mmse" "--streams roi --clin demo_mmse" "--streams cnn+roi --clin mmse"; do echo "$cfg $T" >> $V; done
 T="--cvseed $c --fold $f --seed $s"
 for m in clip_fusion blip_fusion flamingo_style; do for cl in demo demo_mmse; do echo "--model $m --lr 1e-4 --clin $cl $T" >> $B; done; done
 echo "--model efficientnetv2_s --lr 1e-4 $T" >> $B; echo "--model maxvit_tiny --lr 1e-4 $T" >> $B; echo "--model transunet --lr 1e-4 $T" >> $B
 echo "--model swin_base --lr 3e-5 $T" >> $B; echo "--model deit3_base --lr 3e-5 $T" >> $B
 echo "--model convnext_tiny --lr 1e-5 $T" >> $B; echo "--model vit_base --lr 1e-5 $T" >> $B; echo "--model medvit --lr 1e-5 $T" >> $B
done; done; done; wc -l $V $B | head -2
tmux new-session -d -s f2 "export R1_OUT=r1_final2_v3; bash pargrid.sh r1_oasis_v3.py $V 12 2>&1 | tee ../results/r1f2_v3.log; export R1_OUT=r1_final2_bl; bash pargrid.sh r1_oasis.py $B 9 2>&1 | tee ../results/r1f2_bl.log; bash pargrid.sh r1_oasis.py $B 6 2>&1 | tee -a ../results/r1f2_bl.log; export R1_OUT=r1_final2_v3; bash pargrid.sh r1_oasis_v3.py $V 9 2>&1 | tee -a ../results/r1f2_v3.log; echo F2_ALL_DONE >> ../results/r1f2_bl.log" </dev/null >/dev/null 2>&1; tmux ls | grep f2
