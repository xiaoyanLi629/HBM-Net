# Additional input-modality controls and stage-attention read-out for the frozen HBM-Net v3.
# Not part of model selection: these runs start only after the main ADNI evaluation has finished.
cd "$(dirname "$0")"
mk() { # $1 = out file, $2 = cvseeds, $3 = extra
 : > $1; for c in $2; do for s in 0 1; do for f in 0 1 2 3 4; do T="--cvseed $c --fold $f --seed $s --clin_lr 1e-2"
  for cfg in "--streams cnn --clin none" "--streams roi --clin none" "--streams cnn+roi --clin none --wav 1" "--streams cnn+roi --clin demo --wav 1"; do echo "$cfg $T" >> $1; done; done; done; done; }
mka() { : > $1; for c in $2; do for s in 0 1; do for f in 0 1 2 3 4; do echo "--streams cnn+roi --clin demo --save_att 1 --cvseed $c --fold $f --seed $s --clin_lr 1e-2" >> $1; done; done; done; }
mk ../jobs/r1ctrl_jobs_oasis.txt "99 11 22 33 44"; mk ../jobs/r1ctrl_jobs_adni.txt "99 11"; mka ../jobs/r1att_jobs_oasis.txt "99 11 22 33 44"; mka ../jobs/r1att_jobs_adni.txt "99 11"; wc -l r1ctrl_jobs_*.txt r1att_jobs_*.txt
until grep -q ADNI_ALL_DONE ../results/r1adni_bl.log 2>/dev/null; do sleep 60; done
G="0 1 2 3"; A=${HBMNET_SCRATCH:-../scratch}/adni_cache_final
( export R1_OUT=r1_ctrl_oasis; bash pargrid_g.sh r1_oasis_v3.py ../jobs/r1ctrl_jobs_oasis.txt 16 "$G" ) 2>&1 | tee ../results/r1ctrl.log
( export R1_OUT=r1_att_oasis; bash pargrid_g.sh r1_oasis_v3.py ../jobs/r1att_jobs_oasis.txt 16 "$G" ) 2>&1 | tee -a ../results/r1ctrl.log
( export OASIS_CACHE=$A R1_OUT=r1_ctrl_adni; bash pargrid_g.sh r1_oasis_v3.py ../jobs/r1ctrl_jobs_adni.txt 16 "$G" ) 2>&1 | tee -a ../results/r1ctrl.log
( export OASIS_CACHE=$A R1_OUT=r1_att_adni; bash pargrid_g.sh r1_oasis_v3.py ../jobs/r1att_jobs_adni.txt 16 "$G" ) 2>&1 | tee -a ../results/r1ctrl.log
echo CTRL_ALL_DONE >> ../results/r1ctrl.log
