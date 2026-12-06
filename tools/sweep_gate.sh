#!/bin/bash
# BPPL confidence-gate threshold sweep, single organ, fold 0 (GDAT+BPPL, T=1.0).
# usage: GPU=2 bash sweep_gate.sh "mixed:0 mixed:0.2 ..."   (organ:tau, tau=none -> BPPL off)
cd "$(dirname "$0")/.."
OUT=${OUT:-./output_gate}
mkdir -p $OUT logs_gate
for job in $1; do
  organ=${job%%:*}; tau=${job##*:}
  if [ "$tau" = "none" ]; then extra="--use_ppl 0"; else extra="--ppl_tau $tau"; fi
  title=gate_${organ}_tau${tau}_f0
  [ -f $OUT/$title.json ] && grep -q '"n_tasks_done": 1' $OUT/$title.json && continue
  CUDA_VISIBLE_DEVICES=$GPU ${PYTHON:-python} continual/main/continual_instance/run.py \
    --dataset_root ${ROOT_DIR:-./data/comel_cache} --organ $organ --n_tasks 1 \
    --cl_method ft --fold 0 --num_epoch 100 --precision bf16 --num_workers 2 --save_ckpt 0 \
    --output_path $OUT --log_iter 1000 --title $title $extra > logs_gate/$title.log 2>&1
done
